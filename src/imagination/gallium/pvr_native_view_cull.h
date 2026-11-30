/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */
#ifndef PVR_NATIVE_VIEW_CULL_H
#define PVR_NATIVE_VIEW_CULL_H

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define NATIVE_CULL_NEON 1
#else
#define NATIVE_CULL_NEON 0
#endif

struct native_cull_view {
   float matrix[4][4], scale[2];
   uint64_t serial;
   unsigned kept, first_kept;
   bool positive, halfz;
   uint16_t *indices;
};

/* Padded so that one vector load reads a whole entry. */
struct native_projected_position {
   float x, y;
   unsigned clip, pad;
};

enum { native_projection_block = 64 };
struct native_projection_bounds {
   float lo[3], hi[3];
};

struct native_cull_mesh {
   unsigned offset, next_view, first_count, points;
   uint64_t window_serial;
   float extent[3];
   struct native_projection_bounds *bounds;
   float (*position)[3];
   struct native_projected_position *window;
   void *corners;
   uint16_t *indices;
   struct native_cull_view views[2];
};

/* GPU-side locality can duplicate whole vertices. The software projection
 * needs only unique XYZ positions and a mapping for each triangle corner.
 * Keep that mapping separate from the original 16-bit hardware indices. */
static struct native_cull_mesh *
native_cull_mesh_create(const struct native_vertex_cache *cache, unsigned offset)
{
   const unsigned count = cache->vertices, vertices = cache->unique;
   unsigned stride = cache->output[0].stride;
   size_t bytes = (size_t)count * sizeof(uint16_t);
   if (offset + 12 > stride || (uint64_t)vertices * stride > cache->index_offset ||
       cache->index_offset + bytes > cache->bo.size || vertices > count)
      return NULL;
   size_t entries = util_next_power_of_two(2 * vertices);
   size_t blocks = DIV_ROUND_UP(vertices, native_projection_block);
   size_t corner_bytes = vertices <= UINT16_MAX + 1u ? 2 : 4;
   struct native_cull_mesh *mesh = calloc(1, sizeof(*mesh) +
      blocks * sizeof(struct native_projection_bounds) +
      (size_t)vertices * (3 * sizeof(float) + sizeof(struct native_projected_position)) +
      (size_t)count * corner_bytes + 3 * bytes);
   uint32_t *table = calloc(entries + vertices, sizeof(*table));
   if (!mesh || !table) {
      free(mesh);
      free(table);
      return NULL;
   }

   mesh->offset = offset;
   mesh->first_count = cache->split.first_count ? cache->split.first_count : count;
   mesh->bounds = (struct native_projection_bounds *)(mesh + 1);
   mesh->position = (float (*)[3])(mesh->bounds + blocks);
   mesh->window = (struct native_projected_position *)(mesh->position + vertices);
   mesh->corners = mesh->window + vertices;
   uint32_t *point_id = table + entries;
   const uint8_t *packed = cache->bo.map;
   for (unsigned i = 0; i < vertices; i++) {
      float xyz[3];
      memcpy(xyz, packed + (size_t)i * stride + offset, sizeof(xyz));
      unsigned slot = _mesa_hash_data(xyz, sizeof(xyz)) & (entries - 1);
      while (table[slot] && memcmp(xyz, mesh->position[table[slot] - 1], sizeof(xyz)))
         slot = (slot + 1) & (entries - 1);
      if (!table[slot]) {
         struct native_projection_bounds *b = mesh->bounds + mesh->points / native_projection_block;
         for (unsigned k = 0; k < 3; k++) {
            if (!(fabsf(xyz[k]) < 1e12f))
               goto fail;
            mesh->extent[k] = MAX2(mesh->extent[k], fabsf(xyz[k]));
            if (!(mesh->points % native_projection_block))
               b->lo[k] = b->hi[k] = xyz[k];
            else {
               b->lo[k] = MIN2(b->lo[k], xyz[k]);
               b->hi[k] = MAX2(b->hi[k], xyz[k]);
            }
         }
         memcpy(mesh->position[mesh->points], xyz, sizeof(xyz));
         table[slot] = ++mesh->points;
      }
      point_id[i] = table[slot] - 1;
   }
   bool narrow = mesh->points <= UINT16_MAX + 1u;
   mesh->indices = (uint16_t *)((uint8_t *)mesh->corners + (narrow ? 2u : 4u) * count);
   for (unsigned k = 0; k < ARRAY_SIZE(mesh->views); k++)
      mesh->views[k].indices = mesh->indices + (1 + k) * count;
   memcpy(mesh->indices, packed + cache->index_offset, bytes);
   for (unsigned i = 0; i < count; i++) {
      unsigned id = (i < mesh->first_count ? 0 : cache->split.second_base) + mesh->indices[i];
      if (id >= vertices)
         goto fail;
      if (narrow)
         ((uint16_t *)mesh->corners)[i] = point_id[id];
      else
         ((uint32_t *)mesh->corners)[i] = point_id[id];
   }
   free(table);
   return mesh;
fail:
   free(table);
   free(mesh);
   return NULL;
}

static void
native_project_clipped_block(struct native_cull_mesh *mesh, const struct native_cull_view *view,
                             unsigned begin, unsigned end, const float e[4], float min_w)
{
   const float (*m)[4] = view->matrix;
   for (unsigned i = begin; i < end; i++) {
      const float *p = mesh->position[i];
      float v[4];
      for (unsigned k = 0; k < 4; k++)
         v[k] = (m[k][0]*p[0] + m[k][1]*p[1]) + (m[k][2]*p[2] + m[k][3]);
      float w = v[3];
      unsigned outside = 0;
      bool interior = w > min_w;
      for (unsigned k = 0; k < 3; k++) {
         float error = e[k] + e[3];
         float low = (k == 2 && view->halfz ? 0 : w) + v[k], high = w - v[k];
         outside |= (unsigned)(low < -error) << (2*k);
         outside |= (unsigned)(high < -error) << (2*k + 1);
         interior &= low > error && high > error;
      }
      float inv = interior ? 1.0f / w : 0.0f;
      mesh->window[i] = (struct native_projected_position){
         v[0] * inv * view->scale[0], v[1] * inv * view->scale[1], outside | (interior << 6)
      };
   }
}

#if NATIVE_CULL_NEON
/* Project whole groups of four positions in a block that needs no clipping.
 * Keep the scalar order of operations so that the results are identical. */
static ALWAYS_INLINE unsigned
native_project_inside_neon(struct native_cull_mesh *mesh, const struct native_cull_view *view,
                           unsigned i, unsigned end)
{
   const float (*m)[4] = view->matrix;
   for (; i + 4 <= end; i += 4) {
      const float32x4x3_t p = vld3q_f32(mesh->position[i]);
      float32x4_t v[3];
      for (unsigned k = 0; k < 3; k++) {
         const float *row = m[k == 2 ? 3 : k];
         v[k] = vaddq_f32(vaddq_f32(vmulq_n_f32(p.val[0], row[0]), vmulq_n_f32(p.val[1], row[1])),
                          vaddq_f32(vmulq_n_f32(p.val[2], row[2]), vdupq_n_f32(row[3])));
      }
      const float32x4_t inv = vdivq_f32(vdupq_n_f32(1.0f), v[2]);
      const float32x4x4_t out = {{
         vmulq_n_f32(vmulq_f32(v[0], inv), view->scale[0]),
         vmulq_n_f32(vmulq_f32(v[1], inv), view->scale[1]),
         vreinterpretq_f32_u32(vdupq_n_u32(64)), vdupq_n_f32(0.0f),
      }};
      vst4q_f32(&mesh->window[i].x, out);
   }
   return i;
}

/* Test four triangles at a time. Each comparison uses the same operations
 * as the scalar loop, including its treatment of NaN. */
static ALWAYS_INLINE unsigned
native_cull_triangles_neon(const struct native_projected_position *restrict window,
                           const void *restrict corners, const uint16_t *restrict indices,
                           uint16_t *restrict out, unsigned *begin, unsigned end,
                           unsigned kept, float sign, bool compact)
{
   unsigned i = *begin;
   for (; i + 12 <= end; i += 12) {
      float32x4_t d[4], e[4];
      uint32x4_t clip[4];
      for (unsigned t = 0; t < 4; t++) {
         const uint16_t *narrow = (const uint16_t *)corners + i + 3 * t;
         const uint32_t *wide = (const uint32_t *)corners + i + 3 * t;
         const float32x4_t a = vld1q_f32(&window[compact ? narrow[0] : wide[0]].x);
         const float32x4_t b = vld1q_f32(&window[compact ? narrow[1] : wide[1]].x);
         const float32x4_t c = vld1q_f32(&window[compact ? narrow[2] : wide[2]].x);
         d[t] = vsubq_f32(b, a);
         e[t] = vsubq_f32(c, a);
         clip[t] = vandq_u32(vandq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)),
                             vreinterpretq_u32_f32(c));
      }
      const float32x4_t d01 = vcombine_f32(vget_low_f32(d[0]), vget_low_f32(d[1]));
      const float32x4_t d23 = vcombine_f32(vget_low_f32(d[2]), vget_low_f32(d[3]));
      const float32x4_t e01 = vcombine_f32(vget_low_f32(e[0]), vget_low_f32(e[1]));
      const float32x4_t e23 = vcombine_f32(vget_low_f32(e[2]), vget_low_f32(e[3]));
      const float32x4_t dx = vuzp1q_f32(d01, d23), dy = vuzp2q_f32(d01, d23);
      const float32x4_t ex = vuzp1q_f32(e01, e23), ey = vuzp2q_f32(e01, e23);
      const uint32x4_t mask =
         vuzp1q_u32(vcombine_u32(vget_high_u32(clip[0]), vget_high_u32(clip[1])),
                    vcombine_u32(vget_high_u32(clip[2]), vget_high_u32(clip[3])));
      const float32x4_t area = vsubq_f32(vmulq_f32(dx, ey), vmulq_f32(dy, ex));
      const float32x4_t extent =
         vaddq_f32(vaddq_f32(vaddq_f32(vabsq_f32(dx), vabsq_f32(dy)), vabsq_f32(ex)), vabsq_f32(ey));
      const float32x4_t guard = vaddq_f32(vmulq_n_f32(extent, .25f), vdupq_n_f32(.125f));
      const uint32x4_t away = vandq_u32(vtstq_u32(mask, vdupq_n_u32(64)),
                                        vcgtq_f32(vmulq_n_f32(area, sign), guard));
      const uint32x4_t culled = vorrq_u32(vtstq_u32(mask, vdupq_n_u32(63)), away);
      /* Three indices for each kept triangle, as 16-bit lanes. */
      uint64_t advance = vget_lane_u64(vreinterpret_u64_u16(
         vmovn_u32(vbicq_u32(vdupq_n_u32(3), culled))), 0);
      for (unsigned t = 0; t < 4; t++, advance >>= 16) {
         memcpy(out + kept, indices + i + 3 * t, 3 * sizeof(*indices));
         kept += advance & 3;
      }
   }
   *begin = i;
   return kept;
}
#endif

/* Facing is close to random along a mesh, so branching on it mispredicts
 * often. Always store the triangle and advance the output only if it is kept.
 * The output never passes the input, so the extra store stays in bounds. */
static ALWAYS_INLINE unsigned
native_cull_triangle_range(const struct native_projected_position *restrict window,
                           const void *restrict corners, const uint16_t *restrict indices,
                           uint16_t *restrict out, unsigned begin, unsigned end,
                           unsigned kept, float sign, bool compact)
{
#if NATIVE_CULL_NEON
   kept = native_cull_triangles_neon(window, corners, indices, out, &begin, end, kept, sign, compact);
#endif
   for (unsigned i = begin; i < end; i += 3) {
      const uint16_t *narrow = (const uint16_t *)corners + i;
      const uint32_t *wide = (const uint32_t *)corners + i;
      const struct native_projected_position *a = &window[compact ? narrow[0] : wide[0]];
      const struct native_projected_position *b = &window[compact ? narrow[1] : wide[1]];
      const struct native_projected_position *c = &window[compact ? narrow[2] : wide[2]];
      unsigned mask = a->clip & b->clip & c->clip;
      float dx = b->x-a->x, dy = b->y-a->y, ex = c->x-a->x, ey = c->y-a->y;
      float area = dx*ey-dy*ex;
      /* Covers projection, raster subpixel snapping and face arithmetic. */
      float guard = .25f*(fabsf(dx)+fabsf(dy)+fabsf(ex)+fabsf(ey)) + .125f;
      unsigned outside = (mask & 63) != 0;
      unsigned away = (mask >> 6) & (unsigned)(sign * area > guard);
      memcpy(out + kept, indices + i, 3 * sizeof(*indices));
      kept += 3 * ((outside | away) ^ 1);
   }
   return kept;
}

static unsigned
native_cull_triangles(const struct native_cull_mesh *mesh, const struct native_cull_view *view,
                      unsigned begin, unsigned end, unsigned kept, bool compact)
{
   const float sign = view->positive ? 1.0f : -1.0f;
   return compact ?
      native_cull_triangle_range(mesh->window, mesh->corners, mesh->indices, view->indices,
                                 begin, end, kept, sign, true) :
      native_cull_triangle_range(mesh->window, mesh->corners, mesh->indices, view->indices,
                                 begin, end, kept, sign, false);
}

static void
native_cull_build_view(struct native_cull_mesh *mesh, struct native_cull_view *view, unsigned count)
{
   const float (*m)[4] = view->matrix;
   float e[4];
   for (unsigned k = 0; k < 4; k++) {
      float sum = fabsf(m[k][3]) + 1;
      for (unsigned j = 0; j < 3; j++)
         sum += mesh->extent[j] * fabsf(m[k][j]);
      e[k] = 32 * FLT_EPSILON * sum;
   }
   float min_w = MAX2((e[0] + e[3]) * fabsf(view->scale[0]),
                      (e[1] + e[3]) * fabsf(view->scale[1])) / .03f + e[3];
   double plane[7][4];
   for (unsigned j = 0; j < 4; j++) {
      for (unsigned k = 0; k < 3; k++) {
         plane[2*k][j] = (k == 2 && view->halfz ? 0.0 : (double)m[3][j]) + m[k][j];
         plane[2*k+1][j] = (double)m[3][j] - m[k][j];
      }
      plane[6][j] = m[3][j];
   }
   for (unsigned begin = 0; begin < mesh->points; begin += native_projection_block) {
      const struct native_projection_bounds *b = &mesh->bounds[begin / native_projection_block];
      unsigned end = MIN2(begin + native_projection_block, mesh->points);
      bool inside = true;
      for (unsigned k = 0; k < 7; k++) {
         double lower = plane[k][3];
         for (unsigned j = 0; j < 3; j++)
            lower += plane[k][j] * (plane[k][j] >= 0 ? b->lo[j] : b->hi[j]);
         /* Leave the same rounding margin for every position in the box. */
         if (lower <= (k == 6 ? min_w + e[3] : 2.0 * (e[k/2] + e[3]))) {
            inside = false;
            break;
         }
      }
      if (!inside) {
         native_project_clipped_block(mesh, view, begin, end, e, min_w);
         continue;
      }
      unsigned i = begin;
#if NATIVE_CULL_NEON
      i = native_project_inside_neon(mesh, view, i, end);
#endif
      for (; i < end; i++) {
         const float *p = mesh->position[i];
         float v[3];
         for (unsigned k = 0; k < 3; k++) {
            const float *row = m[k == 2 ? 3 : k];
            v[k] = (row[0]*p[0] + row[1]*p[1]) + (row[2]*p[2] + row[3]);
         }
         float inv = 1.0f / v[2];
         mesh->window[i] = (struct native_projected_position){
            v[0] * inv * view->scale[0], v[1] * inv * view->scale[1], 64
         };
      }
   }
   const bool compact = mesh->points <= UINT16_MAX + 1u;
   /* Only a split on a triangle boundary has a separate first part. */
   const unsigned first = mesh->first_count % 3 ? count : MIN2(mesh->first_count, count);
   view->kept = native_cull_triangles(mesh, view, 0, first, 0, compact);
   view->first_kept = first < count ? view->kept : 0;
   view->kept = native_cull_triangles(mesh, view, first, count, view->kept, compact);
}

/* The culling pass already projected the unique positions. At positive W
 * a clipped triangle lies inside its projected vertices' rectangle. */
static bool
native_projected_damage(const struct native_cull_mesh *mesh, const struct native_cull_view *view,
                        const struct pvr_native_viewport *vp, unsigned width, unsigned height,
                        struct pipe_scissor_state *box)
{
   if (!view || mesh->window_serial != view->serial ||
       memcmp(view->scale, vp->scale, sizeof(view->scale)))
      return false;
   double error[3];
   for (unsigned k = 0; k < 3; k++) {
      const float *row = view->matrix[k == 2 ? 3 : k];
      double mag = fabs(row[3]) + 1;
      for (unsigned j = 0; j < 3; j++)
         mag += fabs(row[j]) * mesh->extent[j];
      error[k] = 32 * FLT_EPSILON * mag;
   }
   float minx = FLT_MAX, miny = FLT_MAX, maxx = -FLT_MAX, maxy = -FLT_MAX;
   for (unsigned i = 0; i < mesh->points; i++) {
      const struct native_projected_position *p = mesh->window + i;
      float x = p->x, y = p->y;
      if (!(p->clip & 64)) {
         const float *pos = mesh->position[i];
         double v[3];
         for (unsigned k = 0; k < 3; k++) {
            const float *m = view->matrix[k == 2 ? 3 : k];
            v[k] = m[3] + (double)m[0]*pos[0] + (double)m[1]*pos[1] + (double)m[2]*pos[2];
         }
         double w = v[2] - error[2];
         if (w <= 0)
            return false;
         for (unsigned k = 0; k < 2; k++) {
            double ratio = v[k] / v[2];
            if (fabs(ratio) > 2 || (error[k] + fabs(ratio)*error[2]) * fabs(vp->scale[k]) > w)
               return false;
         }
         x = v[0] / v[2] * vp->scale[0];
         y = v[1] / v[2] * vp->scale[1];
      }
      minx = MIN2(minx,x);
      maxx = MAX2(maxx,x);
      miny = MIN2(miny,y);
      maxy = MAX2(maxy,y);
   }
   struct pipe_scissor_state bounds = {
      .minx = CLAMP(floor((double)minx + vp->translate[0] - 2), 0, width),
      .miny = CLAMP(floor((double)miny + vp->translate[1] - 2), 0, height),
      .maxx = CLAMP(ceil((double)maxx + vp->translate[0] + 2), 0, width),
      .maxy = CLAMP(ceil((double)maxy + vp->translate[1] + 2), 0, height),
   };
   if (bounds.minx >= bounds.maxx || bounds.miny >= bounds.maxy)
      return false;
   *box = bounds;
   return true;
}

static struct native_cull_view *
native_prepare_packed_cull(struct native_screen *screen, const struct native_context *ctx,
                        unsigned count, uint64_t indices)
{
   struct native_vertex_cache *cache = &screen->vertex_cache;
   const struct pipe_rasterizer_state *r = ctx->rasterizer;
   if (!r || (r->cull_face != PIPE_FACE_FRONT && r->cull_face != PIPE_FACE_BACK) ||
       r->rasterizer_discard || r->fill_front != PIPE_POLYGON_MODE_FILL ||
       r->fill_back != PIPE_POLYGON_MODE_FILL || r->poly_smooth || r->conservative_raster_mode ||
       !r->depth_clip_near || !r->depth_clip_far || r->depth_clamp || r->clip_plane_enable ||
       ctx->vs->info.vs.window_space_position || ctx->vs->info.clip_distance_array_size ||
       ctx->vs->info.cull_distance_array_size ||
       (ctx->vs->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) ||
       !ctx->vs->info.first_ubo_is_default_ubo ||
       !ctx->has_viewport || ctx->invalid_viewport || cache->output_count != 1 ||
       count % 3 || count < 32768 || count > (1u << 20) || !cache->unique ||
       cache->vertices != count || cache->index_size != 2 ||
       indices != cache->bo.address + cache->index_offset)
      return NULL;
   for (unsigned k = 0; k < 2; k++) {
      float size = fabsf(ctx->viewport.scale[k]);
      if (!(size > 0 && size <= 8192 && fabsf(ctx->viewport.translate[k]) <= 8192))
         return NULL;
   }

   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!pos || pos->src[1].ssa->num_components != 4)
      return NULL;
   struct native_clip_transform t = {0};
   float m[4][4];
   const uint32_t *words = native_uniform_data(&ctx->vertex_uniforms);
   for (unsigned k = 0; k < 4; k++) {
      if (!native_clip_expression(&t, k, nir_scalar_resolved(pos->src[1].ssa, k), 0) ||
          t.present[k] != 15)
         return NULL;
      for (unsigned j = 0; j < 4; j++) {
         if (t.words[k][j] >= ctx->vertex_uniforms.dwords)
            return NULL;
         m[k][j] = uif(words[t.words[k][j]]);
         if (!(fabs(m[k][j]) < 1e12f))
            return NULL;
      }
   }
   if (!t.input || t.input->data.location < VERT_ATTRIB_GENERIC0 ||
       t.input->data.location >= VERT_ATTRIB_GENERIC0 + ctx->elements->count ||
       ctx->elements->formats[t.input->data.location] != PIPE_FORMAT_R32G32B32_FLOAT)
      return NULL;
   unsigned offset = 0;
   for (unsigned j = VERT_ATTRIB_GENERIC0; j < t.input->data.location; j++)
      offset += ctx->elements->attrs[j - VERT_ATTRIB_GENERIC0].dwords * 4;
   if (cache->cull && cache->cull->offset != offset) {
      free(cache->cull);
      cache->cull = NULL;
   }
   if (!cache->cull)
      cache->cull = native_cull_mesh_create(cache, offset);
   if (!cache->cull)
      return NULL;

   const bool positive = r->front_ccw ^ (r->cull_face == PIPE_FACE_FRONT);
   struct native_cull_mesh *mesh = cache->cull;
   struct native_cull_view *view = NULL;
   for (unsigned k = 0; k < ARRAY_SIZE(mesh->views); k++) {
      struct native_cull_view *existing = &mesh->views[k];
      if (existing->serial && existing->positive == positive && existing->halfz == r->clip_halfz &&
          !memcmp(existing->scale, ctx->viewport.scale, sizeof(existing->scale)) &&
          !memcmp(existing->matrix, m, sizeof(m))) {
         view = existing;
         break;
      }
   }
   if (!view) {
      view = &mesh->views[mesh->next_view++ % ARRAY_SIZE(mesh->views)];
      memcpy(view->matrix, m, sizeof(m));
      memcpy(view->scale, ctx->viewport.scale, sizeof(view->scale));
      view->positive = positive;
      view->halfz = r->clip_halfz;
      view->serial = ++screen->cull_serial;
      native_cull_build_view(mesh, view, count);
      mesh->window_serial = view->serial;
   }
   if (!view->kept || view->kept == count ||
       (cache->split.first_count && (!view->first_kept || view->first_kept == view->kept)))
      return NULL;
   return view;
}

static unsigned
native_upload_packed_cull(struct native_screen *screen, const struct native_cull_view *view,
                          unsigned count, uint64_t *indices, struct pvr_native_index_split *split)
{
   unsigned slot = screen->render.next_slot;
   struct pvr_native_bo *out = &screen->culled_indices[slot];
   size_t bytes = align((size_t)count * sizeof(uint16_t), page_size);
   if (!out->map || out->size < bytes) {
      screen->cull_upload[slot] = 0;
      if (!native_compute_free_buffer(screen, out) ||
          native_create_resource_bo_locked(screen, out, bytes, DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS))
         return count;
   }
   if (screen->cull_upload[slot] != view->serial) {
      memcpy(out->map, view->indices, view->kept * sizeof(uint16_t));
      screen->cull_upload[slot] = view->serial;
   }
   if (split->first_count)
      split->first_count = view->first_kept;
   *indices = out->address;
   return view->kept;
}
#endif
