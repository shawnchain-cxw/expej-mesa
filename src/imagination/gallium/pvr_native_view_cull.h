/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */
#ifndef PVR_NATIVE_VIEW_CULL_H
#define PVR_NATIVE_VIEW_CULL_H

struct native_cull_view {
   double matrix[4][4], eye[4], radius, eye_radius;
   float scale[2];
   uint64_t serial;
   unsigned kept, first_kept;
   bool positive, halfz;
   uint16_t *indices;
};

struct native_cull_group {
   struct native_position_box box;
   double edge_margin, drift_margin, constant_margin;
   enum { CULL_GROUP_KEEP, CULL_GROUP_REJECT, CULL_GROUP_FACE } action;
};

struct native_cull_triangle {
   double plane[4], edge, relative_edge, normal_bound;
   unsigned group;
};

struct native_cull_mesh {
   unsigned offset, next_view, group_count, first_count;
   double extent[3];
   uint16_t *indices;
   struct native_cull_view views[4];
   struct native_cull_group groups[2 * 16 * 16 * 16];
   struct native_cull_triangle triangles[];
};

/* All object-space plane math and vertex grouping are independent of the
 * view. Reading the write-combined GPU mapping once also makes the runtime
 * scan over triangles and the original indices ordinary cached CPU reads. */
static struct native_cull_mesh *
native_cull_mesh_create(struct native_vertex_cache *cache, unsigned offset)
{
   if (!native_position_boxes(cache, offset / sizeof(float)))
      return NULL;
   unsigned count = cache->vertices, stride = cache->output[0].stride / sizeof(float);
   size_t index_bytes = (size_t)count * sizeof(uint16_t);
   if (cache->index_offset + index_bytes > cache->bo.size)
      return NULL;
   size_t plane_bytes = count / 3 * sizeof(struct native_cull_triangle);
   struct native_cull_mesh *mesh = calloc(1, sizeof(*mesh) + plane_bytes + 5 * index_bytes);
   float *positions = malloc((size_t)cache->unique * stride * sizeof(float));
   uint16_t *ids = calloc(2 * 16 * 16 * 16, sizeof(*ids));
   if (!mesh || !positions || !ids) {
      free(mesh);
      free(positions);
      free(ids);
      return NULL;
   }
   mesh->offset = offset;
   mesh->first_count = cache->split.first_count ? cache->split.first_count : count;
   for (unsigned i = 0; i < ARRAY_SIZE(cache->bounds); i++) {
      const struct native_position_box *box = &cache->bounds[i];
      if (box->lo[0] <= box->hi[0]) {
         for (unsigned k = 0; k < 3; k++)
            mesh->extent[k] = MAX3(mesh->extent[k], fabs(box->lo[k]), fabs(box->hi[k]));
      }
   }
   memcpy(positions, cache->bo.map, (size_t)cache->unique * stride * sizeof(float));
   mesh->indices = (uint16_t *)((uint8_t *)mesh->triangles + plane_bytes);
   memcpy(mesh->indices, (const uint8_t *)cache->bo.map + cache->index_offset, index_bytes);
   for (unsigned i = 0; i < ARRAY_SIZE(mesh->views); i++)
      mesh->views[i].indices = mesh->indices + (1 + i) * count;
   for (unsigned i = 0; i < count; i += 3) {
      unsigned vertex_base = i < mesh->first_count ? 0 : cache->split.second_base;
      const float *corner[3];
      for (unsigned k = 0; k < 3; k++)
         corner[k] = positions + (size_t)(vertex_base + mesh->indices[i+k]) * stride + offset/4;
      struct native_cull_triangle *tri = &mesh->triangles[i/3];
      struct native_position_box box;
      double u[3], v[3], du = 0, dv = 0;
      unsigned key = 0;
      for (unsigned k = 0; k < 3; k++) {
         box.lo[k] = MIN3(corner[0][k],corner[1][k],corner[2][k]);
         box.hi[k] = MAX3(corner[0][k],corner[1][k],corner[2][k]);
         u[k] = (double)corner[1][k] - corner[0][k];
         v[k] = (double)corner[2][k] - corner[0][k];
         tri->edge += fabs(u[k]) + fabs(v[k]);
         unsigned cell = 0;
         if (mesh->extent[k]) {
            du = MAX2(du, fabs(u[k]) / mesh->extent[k]);
            dv = MAX2(dv, fabs(v[k]) / mesh->extent[k]);
            double center = ((double)box.lo[k] + box.hi[k]) * .5;
            cell = MIN2(15u, (unsigned)(8 * (1 + center / mesh->extent[k])));
         }
         key = key*16 + cell;
      }
      tri->relative_edge = du + dv;
      key = key*2 + (tri->relative_edge > .15);
      if (!ids[key]) {
         ids[key] = ++mesh->group_count;
         mesh->groups[ids[key]-1].box = box;
      }
      tri->group = ids[key]-1;
      struct native_position_box *group = &mesh->groups[tri->group].box;
      for (unsigned k = 0; k < 3; k++) {
         group->lo[k] = MIN2(group->lo[k], box.lo[k]);
         group->hi[k] = MAX2(group->hi[k], box.hi[k]);
         unsigned j = (k+1)%3, l = (k+2)%3;
         tri->plane[k] = u[j]*v[l] - u[l]*v[j];
         tri->plane[3] -= tri->plane[k]*corner[0][k];
         tri->normal_bound += fabs(tri->plane[k]);
      }
   }
   free(positions);
   free(ids);
   return mesh;
}

static void native_cull_eye(const double m[4][4], double eye[4])
{
   /* Cofactors of the homogeneous x,y,w projection. Their dot product
    * with a triangle's object-space plane is its signed area numerator. */
   for (unsigned omit = 0; omit < 4; omit++) {
      unsigned j[3], n = 0;
      for (unsigned i = 0; i < 4; i++)
         if (i != omit)
            j[n++] = i;
      unsigned a = j[0], b = j[1], c = j[2];
      eye[omit] = (omit & 1 ? -1.0 : 1.0) *
         (m[0][a] * (m[1][b]*m[3][c] - m[1][c]*m[3][b]) -
          m[0][b] * (m[1][a]*m[3][c] - m[1][c]*m[3][a]) +
          m[0][c] * (m[1][a]*m[3][b] - m[1][b]*m[3][a]));
   }
}

static bool native_cull_view_matches(const struct native_cull_mesh *mesh,
                                     const struct native_cull_view *view,
                                     const double m[4][4], const double eye[4],
                                     const float scale[2], bool positive, bool halfz)
{
   if (!view->serial || positive != view->positive || halfz != view->halfz ||
       view->scale[0] != scale[0] || view->scale[1] != scale[1])
      return false;
   for (unsigned r = 0; r < 4; r++) {
      double change = fabs(m[r][3] - view->matrix[r][3]);
      for (unsigned k = 0; k < 3; k++)
         change += mesh->extent[k] * fabs(m[r][k] - view->matrix[r][k]);
      if (change > view->radius)
         return false;
   }
   double extent = MAX3(mesh->extent[0], mesh->extent[1], mesh->extent[2]);
   double change = MAX3(fabs(eye[0]-view->eye[0]), fabs(eye[1]-view->eye[1]),
                        fabs(eye[2]-view->eye[2])) + extent * fabs(eye[3]-view->eye[3]);
   return change <= view->eye_radius;
}

static void native_cull_build_view(struct native_cull_mesh *mesh, struct native_cull_view *view,
                                   unsigned count)
{
   const double (*m)[4] = view->matrix;
   double extent = MAX3(mesh->extent[0], mesh->extent[1], mesh->extent[2]);
   double eps[4], norm[4], slope[4], scale = MAX2(1.0, extent);
   for (unsigned r = 0; r < 4; r++) {
      norm[r] = fabs(m[r][3]);
      for (unsigned k = 0; k < 3; k++)
         norm[r] += mesh->extent[k] * fabs(m[r][k]);
      slope[r] = MAX3(fabs(m[r][0]), fabs(m[r][1]), fabs(m[r][2]));
      scale = MAX3(scale, slope[r], fabs(m[r][3]));
   }
   view->radius = .012 * norm[3];
   view->eye_radius = .012 * (MAX3(fabs(view->eye[0]),fabs(view->eye[1]),fabs(view->eye[2])) +
                              extent*fabs(view->eye[3]));
   for (unsigned r = 0; r < 4; r++)
      eps[r] = 32 * FLT_EPSILON * (norm[r] + view->radius + 1);
   double cube = scale*scale*scale;
   double uncertainty = 4096 * DBL_EPSILON * cube*cube;
   double sx = fabs(view->scale[0]), sy = fabs(view->scale[1]);
   for (unsigned i = 0; i < mesh->group_count; i++) {
      struct native_cull_group *g = &mesh->groups[i];
      double lo[4], hi[4];
      for (unsigned r = 0; r < 4; r++) {
         lo[r] = hi[r] = m[r][3];
         for (unsigned k = 0; k < 3; k++) {
            double a = m[r][k]*g->box.lo[k], b = m[r][k]*g->box.hi[k];
            lo[r] += MIN2(a,b);
            hi[r] += MAX2(a,b);
         }
         lo[r] -= view->radius + eps[r];
         hi[r] += view->radius + eps[r];
      }
      g->action = CULL_GROUP_KEEP;
      bool interior = lo[3] > 1e-3 && MAX2((eps[0]+eps[3])*sx,(eps[1]+eps[3])*sy) < .03*lo[3];
      for (unsigned r = 0; r < 3; r++) {
         bool zero_near = view->halfz && r == 2;
         if (hi[r] < (zero_near ? 0 : -hi[3]) || lo[r] > hi[3])
            g->action = CULL_GROUP_REJECT;
         interior &= lo[r] > (zero_near ? 0 : -lo[3]) && hi[r] < lo[3];
      }
      if (!interior)
         continue;
      g->action = CULL_GROUP_FACE;
      double inv_area = hi[3]*hi[3]*hi[3]/(sx*sy);
      /* Perspective edge slopes, a quarter-pixel raster guard and the
       * initial bounded matrix change conservatively enclose snapped area. */
      g->edge_margin = .25*inv_area*(sx*(slope[0]+slope[3]) + sy*(slope[1]+slope[3])) / lo[3];
      g->drift_margin = .5*inv_area*view->radius*(sx+sy)/lo[3];
      g->constant_margin = .125*inv_area + uncertainty;
   }
   double sign = (view->positive ^ (view->scale[0]*view->scale[1] < 0)) ? 1.0 : -1.0;
   view->kept = view->first_kept = 0;
   for (unsigned i = 0; i < count; i += 3) {
      if (i == mesh->first_count)
         view->first_kept = view->kept;
      const struct native_cull_triangle *t = &mesh->triangles[i/3];
      const struct native_cull_group *g = &mesh->groups[t->group];
      if (g->action == CULL_GROUP_REJECT)
         continue;
      if (g->action == CULL_GROUP_FACE) {
         double area = 0;
         for (unsigned k = 0; k < 4; k++)
            area += t->plane[k] * view->eye[k];
         double guard = g->edge_margin*t->edge + g->drift_margin*t->relative_edge +
                        g->constant_margin + t->normal_bound*view->eye_radius;
         if (sign*area > guard)
            continue;
      }
      memcpy(view->indices + view->kept, mesh->indices + i, 3*sizeof(*mesh->indices));
      view->kept += 3;
   }
}

static unsigned
native_cull_packed_mesh(struct native_screen *screen, const struct native_context *ctx,
                        unsigned count, uint64_t *indices, struct pvr_native_index_split *split)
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
       *indices != cache->bo.address + cache->index_offset)
      return count;
   for (unsigned k = 0; k < 2; k++) {
      float size = fabsf(ctx->viewport.scale[k]);
      if (!(size > 0 && size <= 8192 && fabsf(ctx->viewport.translate[k]) <= 8192))
         return count;
   }

   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!pos || pos->src[1].ssa->num_components != 4)
      return count;
   struct native_clip_transform t = {0};
   double m[4][4];
   const uint32_t *words = native_uniform_data(&ctx->vertex_uniforms);
   for (unsigned k = 0; k < 4; k++) {
      if (!native_clip_expression(&t, k, nir_scalar_resolved(pos->src[1].ssa, k), 0) ||
          t.present[k] != 15)
         return count;
      for (unsigned j = 0; j < 4; j++) {
         if (t.words[k][j] >= ctx->vertex_uniforms.dwords)
            return count;
         m[k][j] = uif(words[t.words[k][j]]);
         if (!(fabs(m[k][j]) < 1e12f))
            return count;
      }
   }
   if (!t.input || t.input->data.location < VERT_ATTRIB_GENERIC0 ||
       t.input->data.location >= VERT_ATTRIB_GENERIC0 + ctx->elements->count ||
       ctx->elements->formats[t.input->data.location] != PIPE_FORMAT_R32G32B32_FLOAT)
      return count;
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
      return count;

   const bool positive = r->front_ccw ^ (r->cull_face == PIPE_FACE_FRONT);
   struct native_cull_mesh *mesh = cache->cull;
   double eye[4];
   native_cull_eye(m, eye);
   struct native_cull_view *view = NULL;
   for (unsigned j = 0; j < ARRAY_SIZE(mesh->views); j++) {
      if (native_cull_view_matches(mesh, &mesh->views[j], m, eye, ctx->viewport.scale, positive, r->clip_halfz)) {
         view = &mesh->views[j];
         break;
      }
   }
   if (!view) {
      view = &mesh->views[mesh->next_view++ % ARRAY_SIZE(mesh->views)];
      memcpy(view->eye, eye, sizeof(eye));
      memcpy(view->matrix, m, sizeof(m));
      memcpy(view->scale, ctx->viewport.scale, sizeof(view->scale));
      view->positive = positive;
      view->halfz = r->clip_halfz;
      view->serial = ++screen->cull_serial;
      native_cull_build_view(mesh, view, count);
   }
   if (!view->kept || view->kept == count ||
       (split->first_count && (!view->first_kept || view->first_kept == view->kept)))
      return count;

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
