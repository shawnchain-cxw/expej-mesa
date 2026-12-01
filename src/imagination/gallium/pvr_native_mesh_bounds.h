/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */
#ifndef PVR_NATIVE_MESH_BOUNDS_H
#define PVR_NATIVE_MESH_BOUNDS_H
#include <float.h>

/* Recover one scalar term of gl_Position from a constant-buffer word.
 * A separate slot for each input component preserves swizzles and rejects
 * any expression outside a four-term homogeneous transform. */
struct native_clip_transform {
   const nir_variable *input;
   unsigned words[4][4];
   unsigned present[4];
};

static bool
native_clip_uniform(nir_scalar s, unsigned *word)
{
   s = nir_scalar_chase_movs(s);
   if (s.def->bit_size != 32 || nir_def_instr(s.def)->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *load = nir_def_as_intrinsic(s.def);
   if (load->intrinsic != nir_intrinsic_load_ubo || !nir_src_is_const(load->src[0]) ||
       nir_src_as_uint(load->src[0]) || !nir_src_is_const(load->src[1]))
      return false;
   uint64_t offset = nir_src_as_uint(load->src[1]);
   if (offset % 4 || offset / 4 + s.comp >= PVR_NATIVE_VERTEX_CONSTANT_DWORDS)
      return false;
   *word = offset / 4 + s.comp;
   return true;
}

static bool
native_clip_term(struct native_clip_transform *t, unsigned row, unsigned col, unsigned word)
{
   if (col >= 4 || (t->present[row] & BITFIELD_BIT(col)))
      return false;
   t->present[row] |= BITFIELD_BIT(col);
   t->words[row][col] = word;
   return true;
}

static bool
native_clip_expression(struct native_clip_transform *t, unsigned row, nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (depth > 6 || s.def->bit_size != 32)
      return false;
   unsigned word;
   if (native_clip_uniform(s, &word))
      return native_clip_term(t, row, 3, word);
   if (nir_def_instr(s.def)->type != nir_instr_type_alu)
      return false;
   nir_op op = nir_scalar_as_alu(s)->op;
   if (op != nir_op_fadd && op != nir_op_fmul && op != nir_op_ffma)
      return false;
   nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 0));
   nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(s, 1));
   if (op == nir_op_fadd)
      return native_clip_expression(t, row, a, depth + 1) &&
             native_clip_expression(t, row, b, depth + 1);
   if (!native_clip_uniform(b, &word)) {
      if (!native_clip_uniform(a, &word))
         return false;
      a = b;
   }
   const nir_variable *var = pvr_native_filter_input(a, a.comp);
   if (!var || (t->input && t->input != var))
      return false;
   t->input = var;
   return native_clip_term(t, row, a.comp, word) &&
          (op != nir_op_ffma ||
           native_clip_expression(t, row, nir_scalar_chase_alu_src(s, 2), depth + 1));
}

/* Partition an immutable position stream once. Each box includes every
 * vertex assigned to its cell. Projecting the boxes therefore bounds every
 * triangle, even when its vertices belong to different cells. */
static bool
native_position_boxes(struct native_vertex_cache *cache, unsigned word)
{
   if (cache->bounds_ready && cache->bounds_word == word)
      return true;
   unsigned stride = cache->output[0].stride / sizeof(float);
   if (word + 3 > stride || !cache->bo.map || !cache->unique ||
       (uint64_t)cache->unique * cache->output[0].stride > cache->index_offset)
      return false;
   const float *pos = (const float *)cache->bo.map + word;
   struct native_position_box empty = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX,-FLT_MAX,-FLT_MAX}};
   struct native_position_box all = empty;
   for (unsigned v = 0; v < cache->unique; v++) {
      for (unsigned k = 0; k < 3; k++) {
         float x = pos[(size_t)v * stride + k];
         if (!(fabsf(x) < 1e12f))
            return false;
         all.lo[k] = MIN2(all.lo[k],x);
         all.hi[k] = MAX2(all.hi[k],x);
      }
   }
   double scale[3];
   for (unsigned k = 0; k < 3; k++)
      scale[k] = all.hi[k] > all.lo[k] ? 4.0 / ((double)all.hi[k] - all.lo[k]) : 0;
   for (unsigned i = 0; i < ARRAY_SIZE(cache->bounds); i++)
      cache->bounds[i] = empty;
   for (unsigned v = 0; v < cache->unique; v++) {
      const float *p = pos + (size_t)v * stride;
      unsigned cell = 0;
      for (unsigned k = 0; k < 3; k++)
         cell = 4 * cell + MIN2(3u, (unsigned)(((double)p[k] - all.lo[k]) * scale[k]));
      for (unsigned k = 0; k < 3; k++) {
         cache->bounds[cell].lo[k] = MIN2(cache->bounds[cell].lo[k],p[k]);
         cache->bounds[cell].hi[k] = MAX2(cache->bounds[cell].hi[k],p[k]);
      }
   }
   cache->bounds_ready = true;
   cache->bounds_word = word;
   return true;
}

static bool
native_mesh_pixel_bounds(struct native_vertex_cache *cache, const struct native_context *ctx,
                         const struct pvr_native_viewport *vp, uint64_t indices, unsigned count,
                         unsigned width, unsigned height, struct pipe_scissor_state *result)
{
   if (!ctx->vs || !ctx->elements || !ctx->has_viewport || ctx->invalid_viewport ||
       ctx->vertex_uniforms.dwords == 0 || !ctx->vs->info.first_ubo_is_default_ubo ||
       !cache->packed || cache->output_count != 1 || cache->vertices != count ||
       !cache->index_size || indices != cache->bo.address + cache->index_offset ||
       !(fabs(vp->scale[0]) <= 8192 && fabs(vp->scale[1]) <= 8192 &&
         fabs(vp->translate[0]) <= 8192 && fabs(vp->translate[1]) <= 8192))
      return false;
   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!pos || pos->src[1].ssa->num_components != 4)
      return false;

   /* Only x, y and w enter the screen bound. Additional clipping can only
    * shrink coverage. The fallback handles positions crossing the eye plane. */
   struct native_clip_transform transform = {0};
   double m[3][4];
   const uint32_t *words = native_uniform_data(&ctx->vertex_uniforms);
   for (unsigned r = 0; r < 3; r++) {
      unsigned k = r == 2 ? 3 : r;
      if (!native_clip_expression(&transform,k,nir_scalar_resolved(pos->src[1].ssa,k),0) ||
          transform.present[k] != 15)
         return false;
      for (unsigned j = 0; j < 4; j++) {
         if (transform.words[k][j] >= ctx->vertex_uniforms.dwords)
            return false;
         m[r][j] = uif(words[transform.words[k][j]]);
         if (!(fabs(m[r][j]) < 1e12))
            return false;
      }
   }
   unsigned loc = transform.input->data.location;
   if (loc < VERT_ATTRIB_GENERIC0 || loc >= VERT_ATTRIB_GENERIC0 + ctx->elements->count ||
       ctx->elements->formats[loc] != PIPE_FORMAT_R32G32B32_FLOAT)
      return false;
   unsigned word = 0;
   for (unsigned i = VERT_ATTRIB_GENERIC0; i < loc; i++)
      word += ctx->elements->attrs[i - VERT_ATTRIB_GENERIC0].dwords;
   if (!native_position_boxes(cache,word))
      return false;

   double low[2] = {width,height}, high[2] = {0,0};
   for (unsigned i = 0; i < ARRAY_SIZE(cache->bounds); i++) {
      const struct native_position_box *box = &cache->bounds[i];
      if (box->lo[0] > box->hi[0])
         continue;
      double lo[3], hi[3];
      for (unsigned r = 0; r < 3; r++) {
         lo[r] = hi[r] = m[r][3];
         double magnitude = fabs(m[r][3]);
         for (unsigned j = 0; j < 3; j++) {
            double a=m[r][j]*box->lo[j], b=m[r][j]*box->hi[j];
            lo[r] += MIN2(a,b);
            hi[r] += MAX2(a,b);
            magnitude += MAX2(fabs(a),fabs(b));
         }
         double error = 32 * FLT_EPSILON * magnitude + 16 * FLT_MIN;
         lo[r] -= error;
         hi[r] += error;
      }
      if (lo[2] < 1e-3)
         return false;
      for (unsigned k = 0; k < 2; k++) {
         double a=lo[k]/(lo[k]<0 ? lo[2] : hi[2]);
         double b=hi[k]/(hi[k]>0 ? lo[2] : hi[2]);
         a = a*vp->scale[k]+vp->translate[k];
         b = b*vp->scale[k]+vp->translate[k];
         low[k] = MIN2(low[k],MIN2(a,b)-2);
         high[k] = MAX2(high[k],MAX2(a,b)+2);
      }
   }
   struct pipe_scissor_state box = {
      .minx=CLAMP(floor(low[0]),0,width), .miny=CLAMP(floor(low[1]),0,height),
      .maxx=CLAMP(ceil(high[0]),0,width), .maxy=CLAMP(ceil(high[1]),0,height),
   };
   if (box.minx >= box.maxx || box.miny >= box.maxy)
      return false;
   *result = box;
   return true;
}

/* Bound a short nonindexed draw from its own vertices. Every position must
 * have positive W, so the projected vertices enclose the triangles. Clipping
 * and the scissor can only reduce the covered area. The application must not
 * change vertices that a recorded draw uses, so their mapping is current
 * unless the GPU can write the buffer. */
static bool
native_small_draw_bounds(const struct native_context *ctx, const struct pipe_draw_start_count_bias *draw,
                         enum pvr_native_topology topology, const struct pipe_draw_info *info,
                         const struct native_indexed_draw *indexed, const struct pvr_native_viewport *vp,
                         const unsigned min[2], const unsigned max[2], struct pipe_scissor_state *result)
{
   const struct pipe_rasterizer_state *rast = ctx->rasterizer;
   if (indexed || !info || info->instance_count != 1 || !draw->count || draw->count > 48 ||
       !pvr_native_is_triangle(topology) || ctx->gs || ctx->tcs || ctx->tes ||
       !ctx->vs || !ctx->elements || !ctx->has_viewport || ctx->invalid_viewport || !rast ||
       rast->rasterizer_discard || rast->fill_front != PIPE_POLYGON_MODE_FILL ||
       rast->fill_back != PIPE_POLYGON_MODE_FILL || rast->poly_smooth ||
       rast->conservative_raster_mode != PIPE_CONSERVATIVE_RASTER_OFF ||
       ctx->vs->info.vs.window_space_position || ctx->vs->info.writes_memory ||
       (ctx->vs->info.outputs_written & (VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)) ||
       !ctx->vertex_uniforms.dwords || !ctx->vs->info.first_ubo_is_default_ubo ||
       !(fabs(vp->scale[0]) <= 8192 && fabs(vp->scale[1]) <= 8192 &&
         fabs(vp->translate[0]) <= 8192 && fabs(vp->translate[1]) <= 8192))
      return false;
   const nir_intrinsic_instr *pos = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!pos || pos->src[1].ssa->num_components != 4)
      return false;
   struct native_clip_transform transform = {0};
   double m[3][4] = {{0}};
   const uint32_t *words = native_uniform_data(&ctx->vertex_uniforms);
   for (unsigned r = 0; r < 3; r++) {
      unsigned k = r == 2 ? 3 : r;
      if (!native_clip_expression(&transform, k, nir_scalar_resolved(pos->src[1].ssa, k), 0))
         return false;
      u_foreach_bit(j, transform.present[k]) {
         if (transform.words[k][j] >= ctx->vertex_uniforms.dwords)
            return false;
         m[r][j] = uif(words[transform.words[k][j]]);
         if (!(fabs(m[r][j]) < 1e12))
            return false;
      }
   }
   if (!transform.input || transform.input->data.location < VERT_ATTRIB_GENERIC0 ||
       transform.input->data.location >= VERT_ATTRIB_GENERIC0 + ctx->elements->count)
      return false;
   const unsigned elem = transform.input->data.location - VERT_ATTRIB_GENERIC0;
   const enum pipe_format format = ctx->elements->formats[transform.input->data.location];
   if ((format != PIPE_FORMAT_R32G32_FLOAT && format != PIPE_FORMAT_R32G32B32_FLOAT) ||
       ctx->elements->attrs[elem].divisor)
      return false;
   const unsigned components = format == PIPE_FORMAT_R32G32_FLOAT ? 2 : 3;
   const unsigned vb = ctx->elements->attrs[elem].buffer;
   const unsigned stride = ctx->elements->attrs[elem].stride;
   const struct native_resource *vertices = (const struct native_resource *)ctx->vertices[vb];
   const unsigned read_only = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_INDEX_BUFFER | PIPE_BIND_CONSTANT_BUFFER;
   if (!vertices || !vertices->bo.map || !stride || (vertices->base.bind & ~read_only) ||
       p_atomic_read(&vertices->gpu_write_binding))
      return false;
#ifdef HAVE_POWERVR
   if (vertices->shared || vertices->scanout)
      return false;
#endif
   uint64_t offset = (uint64_t)ctx->vertex_offset[vb] + ctx->elements->attrs[elem].offset +
                     (uint64_t)draw->start * stride;
   if (offset + (uint64_t)(draw->count - 1) * stride + components * sizeof(float) > vertices->base.width0)
      return false;

   double low[2] = {INFINITY, INFINITY}, high[2] = {-INFINITY, -INFINITY};
   for (unsigned v = 0; v < draw->count; v++) {
      float xyz[3] = {0.0f, 0.0f, 0.0f};
      memcpy(xyz, (const uint8_t *)vertices->bo.map + offset + (size_t)v * stride, components * sizeof(float));
      double clip[3], error[3];
      for (unsigned r = 0; r < 3; r++) {
         double magnitude = fabs(m[r][3]);
         clip[r] = m[r][3];
         for (unsigned j = 0; j < 3; j++) {
            if (!(fabsf(xyz[j]) < 1e12f))
               return false;
            clip[r] += m[r][j] * xyz[j];
            magnitude += fabs(m[r][j] * xyz[j]);
         }
         error[r] = 32 * FLT_EPSILON * magnitude + 16 * FLT_MIN;
      }
      double w_low = clip[2] - error[2], w_high = clip[2] + error[2];
      if (!(w_low >= 1e-3))
         return false;
      for (unsigned k = 0; k < 2; k++) {
         double a = clip[k] - error[k], b = clip[k] + error[k];
         a = a / (a < 0 ? w_low : w_high) * vp->scale[k] + vp->translate[k];
         b = b / (b > 0 ? w_low : w_high) * vp->scale[k] + vp->translate[k];
         if (!isfinite(a) || !isfinite(b))
            return false;
         low[k] = MIN2(low[k], MIN2(a, b) - 2);
         high[k] = MAX2(high[k], MAX2(a, b) + 2);
      }
   }
   struct pipe_scissor_state box = {
      .minx = CLAMP(floor(low[0]), min[0], max[0]), .miny = CLAMP(floor(low[1]), min[1], max[1]),
      .maxx = CLAMP(ceil(high[0]), min[0], max[0]), .maxy = CLAMP(ceil(high[1]), min[1], max[1]),
   };
   if (box.minx >= box.maxx || box.miny >= box.maxy)
      return false;
   *result = box;
   return true;
}
#endif
