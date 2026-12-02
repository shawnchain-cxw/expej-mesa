/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_CONSTANT_FILTER_H
#define PVR_NATIVE_CONSTANT_FILTER_H

/* Classify the immutable snapshot on the GPU. Store right endpoints for
 * adjacent identical blocks so that the draw only visits one entry per row. */
static nir_def *
native_snapshot_texel(nir_builder *b, nir_def *x, nir_def *y, unsigned width, unsigned height)
{
   x = nir_imin(b, x, nir_imm_int(b, width - 1));
   y = nir_imin(b, y, nir_imm_int(b, height - 1));
   nir_def *coord = nir_fadd_imm(b, nir_i2f32(b, nir_vec2(b, x, y)), 0.5f);
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->coord_components = 2;
   tex->dest_type = nir_type_float32;
   tex->src[0] = (nir_tex_src){.src_type = nir_tex_src_coord, .src = nir_src_for_ssa(coord)};
   tex->src[1] = (nir_tex_src){.src_type = nir_tex_src_lod, .src = nir_src_for_ssa(nir_imm_float(b, 0))};
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return nir_pack_unorm_4x8(b, &tex->def);
}

enum { native_snapshot_scan_threads = 32 };

static pco_shader *
native_build_snapshot_classifier(struct native_screen *screen, unsigned width, unsigned height,
                                  struct pvr_native_compute_resources *resources)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, pco_nir_options(),
                                                  "PowerVR constant color tiles");
   b.shader->info.workgroup_size[0] = native_snapshot_scan_threads;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ssbos = 1;
   unsigned columns = DIV_ROUND_UP(width, native_constant_source_block);
   unsigned rows = DIV_ROUND_UP(height, native_constant_source_block);
   nir_def *index = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_push_if(&b, nir_ult(&b, index, nir_imm_int(&b, columns * rows)));

   nir_def *x = nir_umod(&b, index, nir_imm_int(&b, columns));
   x = nir_imul_imm(&b, x, native_constant_source_block);
   nir_def *y = nir_udiv(&b, index, nir_imm_int(&b, columns));
   y = nir_imul_imm(&b, y, native_constant_source_block);
   nir_def *reference = native_snapshot_texel(&b, x, y, width, height);
   const unsigned scan_width = native_constant_source_block;
   nir_variable *pixel = nir_local_variable_create(b.impl, glsl_uint_type(), "tile_pixel");
   nir_store_var(&b, pixel, nir_imm_int(&b, 1), 1);
   nir_push_loop(&b);
   nir_def *position = nir_load_var(&b, pixel);
   nir_push_if(&b, nir_uge(&b, position, nir_imm_int(&b, scan_width * scan_width)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_def *sx = nir_iadd(&b, x, nir_umod(&b, position, nir_imm_int(&b, scan_width)));
   nir_def *sy = nir_iadd(&b, y, nir_udiv(&b, position, nir_imm_int(&b, scan_width)));
   nir_def *value = native_snapshot_texel(&b, sx, sy, width, height);
   nir_push_if(&b, nir_ine(&b, value, reference));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_store_var(&b, pixel, nir_iadd_imm(&b, position, 1), 1);
   nir_pop_loop(&b, NULL);

   nir_def *uniform = nir_ieq(&b, nir_load_var(&b, pixel), nir_imm_int(&b, scan_width * scan_width));
   nir_def *result = nir_vec2(&b, reference, nir_b2i32(&b, uniform));
   nir_store_ssbo(&b, result, nir_imm_int(&b, 0),
                  nir_imul_imm(&b, index, sizeof(struct native_constant_tile)),
                  .write_mask = 3, .align_mul = sizeof(struct native_constant_tile));
   nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, b.impl);
   pco_shader *shader = pvr_native_compile_compute(screen->compiler, b.shader, resources,
                                                    screen->compute_local_mem_dwords);
   ralloc_free(b.shader);
   return shader;
}

static void
native_classify_snapshot_locked(struct native_screen *screen, struct native_color_snapshot *snapshot)
{
   struct native_snapshot_classifier *classifier = &snapshot->classifier;
   if (classifier->generation == snapshot->generation)
      return;
   classifier->generation = snapshot->generation;
   classifier->valid = false;
   struct native_resource *owner = snapshot->owner;
   unsigned width = owner->base.width0, height = owner->base.height0;
   if ((owner->base.format != PIPE_FORMAT_R8G8B8A8_UNORM &&
        owner->base.format != PIPE_FORMAT_B8G8R8A8_UNORM) ||
       width < native_constant_source_block || height < native_constant_source_block ||
       width > 2048 || height > 2048)
      return;

   if (!classifier->shader || classifier->width != width || classifier->height != height) {
      ralloc_free(classifier->shader);
      classifier->shader = native_build_snapshot_classifier(screen, width, height, &classifier->resources);
      classifier->width = width;
      classifier->height = height;
   }
   if (!classifier->shader || classifier->resources.textures != 1 ||
       classifier->resources.ssbo[0] == UINT32_MAX)
      return;
   const pco_data *data = pco_shader_data(classifier->shader);
   if (data->cs.zero_shmem || data->cs.zero_global_shmem || data->cs.global_shmem_bytes)
      return;
   unsigned count = DIV_ROUND_UP(width, native_constant_source_block) * DIV_ROUND_UP(height, native_constant_source_block);
   unsigned bytes = count * sizeof(struct native_constant_tile);
   if (!native_finish_draws_locked(screen) || !native_priority_compute_init(screen, NATIVE_PRIORITY_NORMAL))
      return;
   if (!classifier->map.map || classifier->map.size < bytes) {
      if (!native_compute_free_buffer(screen, &classifier->map) ||
          native_create_resource_bo_locked(screen, &classifier->map, ALIGN_POT(bytes, page_size),
             DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS | DRM_PVR_BO_BYPASS_DEVICE_CACHE))
         return;
   }
   if (!native_compute_upload(screen, pco_shader_binary_data(classifier->shader),
                              pco_shader_binary_size(classifier->shader), NULL))
      return;

   struct compute_commands *commands = screen->compute_commands.map;
   memset(commands->descriptors, 0, sizeof(commands->descriptors));
   struct pvr_native_color_surface surface = native_color_surface(owner, (struct native_color_slice){0});
   surface.address = snapshot->bo.address + snapshot->compression_header;
   if (snapshot->compression_header) {
      surface.pitch = 0;
      surface.fbc = PVR_NATIVE_FBC_8X8;
   }
   if (!native_compute_prepare_private(screen, &data->common, commands->descriptors) ||
       !native_color_load_state(&surface, commands->descriptors + classifier->resources.texture_base))
      return;
   uint32_t *buffer = commands->descriptors + classifier->resources.ssbo[0];
   buffer[0] = classifier->map.address;
   buffer[1] = classifier->map.address >> 32;
   buffer[2] = bytes;
   const unsigned grid[3] = { DIV_ROUND_UP(count, native_snapshot_scan_threads), 1, 1 };
   if (!native_compute_execute(screen, NATIVE_PRIORITY_NORMAL, data, grid, 0, 0, 0))
      return;

   struct native_constant_run *runs = realloc(classifier->runs, count * sizeof(*runs));
   if (!runs)
      return;
   classifier->runs = runs;
   const struct native_constant_tile *tiles = classifier->map.map;
   const unsigned columns = DIV_ROUND_UP(width, native_constant_source_block);
   for (unsigned row = 0; row < count; row += columns) {
      struct native_constant_run next = {0};
      for (unsigned end = columns; end; end--) {
         const unsigned index = row + end - 1;
         const uint32_t color = tiles[index].rgba;
         const unsigned right = tiles[index].uniform ? (next.rgba == color ? MAX2(next.right, end) : end) : 0;
         runs[index] = next = (struct native_constant_run){color, right};
      }
   }
   classifier->valid = true;
}

enum { native_constant_draw_block = 8, native_constant_max_rects = 32 };

struct native_constant_filter_rect {
   struct pipe_scissor_state box;
   uint32_t rgba;
};

struct native_constant_filter_vertex {
   float xy[2];
   uint32_t rgba;
};

struct native_constant_filter_pass {
   struct native_context ctx;
   struct native_resource vertex;
};

enum {
   native_constant_vertex_stride = ALIGN_POT(native_constant_max_rects * 6 *
                                              sizeof(struct native_constant_filter_vertex), 64),
};

static bool
native_constant_filter_geometry(const struct native_context *ctx,
                                const struct pipe_draw_start_count_bias *draw,
                                struct pvr_native_filter_draw_key filter,
                                const unsigned min[2], const unsigned max[2],
                                double origin[2], int direction[2],
                                struct pipe_scissor_state *box)
{
   const nir_intrinsic_instr *position = pvr_native_filter_output(ctx->vs, VARYING_SLOT_POS);
   if (!position)
      return false;
   nir_scalar z = nir_scalar_resolved(position->src[1].ssa, 2);
   if (!nir_scalar_is_const(z) || nir_scalar_as_float(z) != 0.0f)
      return false;

   unsigned position_attr, uv_attr;
   float clip[2][4], uv[2][4];
   if (!pvr_native_filter_vertex_attributes(ctx->vs, filter.varying, &position_attr, &uv_attr) ||
       !native_filter_read_vec2(ctx, draw, position_attr, clip) ||
       !native_filter_read_vec2(ctx, draw, uv_attr, uv))
      return false;

   unsigned low[2], high[2], corner[4] = {0};
   double windows[2][4];
   for (unsigned axis = 0; axis < 2; axis++) {
      double lo = INFINITY, hi = -INFINITY;
      double *window = windows[axis];
      for (unsigned v = 0; v < 4; v++) {
         window[v] = (double)clip[axis][v] * ctx->viewport.scale[axis] + ctx->viewport.translate[axis];
         lo = MIN2(lo, window[v]);
         hi = MAX2(hi, window[v]);
      }
      double first = round(lo), last = round(hi);
      if (fabs(lo - first) > 1.0 / 1024 || fabs(hi - last) > 1.0 / 1024 ||
          first >= max[axis] || last <= min[axis] || first >= last)
         return false;

      unsigned opposite = 0;
      for (unsigned v = 0; v < 4; v++) {
         if (window[v] == hi)
            corner[v] |= 1u << axis;
         else if (window[v] != lo)
            return false;
         if (window[v] != window[0])
            opposite = v;
      }
      direction[axis] = (uv[axis][opposite] > uv[axis][0]) == (window[opposite] > window[0]) ? 1 : -1;
      origin[axis] = (double)uv[axis][0] * filter.extent[axis] - direction[axis] * window[0];
      low[axis] = MAX2(first, min[axis]);
      high[axis] = MIN2(last, max[axis]);
   }

   unsigned unique = BITFIELD_BIT(corner[0]) | BITFIELD_BIT(corner[1]) |
                     BITFIELD_BIT(corner[2]) | BITFIELD_BIT(corner[3]);
   if (unique != BITFIELD_MASK(4) || (corner[1] ^ corner[2]) != 3)
      return false;
   const double area = (windows[0][1] - windows[0][0]) * (windows[1][2] - windows[1][0]) -
                       (windows[1][1] - windows[1][0]) * (windows[0][2] - windows[0][0]);
   /* Match the window-space winding used for native snapshot draws.
    * The quad's diagonals establish that both strip triangles agree. */
   const bool front = (area < 0) == ctx->rasterizer->front_ccw;
   if (ctx->rasterizer->cull_face & (front ? PIPE_FACE_FRONT : PIPE_FACE_BACK))
      return false;
   *box = (struct pipe_scissor_state){low[0], low[1], high[0], high[1]};
   return true;
}

static uint32_t
native_constant_filter_color(const struct native_color_snapshot *snapshot,
                             unsigned x0, unsigned y0, unsigned x1, unsigned y1)
{
   if (x0 >= x1 || y0 >= y1)
      return 0;
   if (!snapshot->active) {
      for (unsigned i = 0; i < snapshot->regions.count; i++) {
         const struct pipe_scissor_state *dirty = &snapshot->regions.boxes[i];
         if (dirty->minx < x1 && dirty->maxx > x0 && dirty->miny < y1 && dirty->maxy > y0)
            return 0;
      }
   }
   const struct native_snapshot_classifier *classifier = &snapshot->classifier;
   const unsigned columns = DIV_ROUND_UP(classifier->width, native_constant_source_block);
   const unsigned left = x0 / native_constant_source_block, top = y0 / native_constant_source_block;
   const unsigned right = DIV_ROUND_UP(x1, native_constant_source_block);
   const unsigned bottom = DIV_ROUND_UP(y1, native_constant_source_block);
   const struct native_constant_run *row = classifier->runs + top * columns + left;
   const uint32_t rgba = row->rgba;
   for (unsigned y = top; y < bottom; y++, row += columns) {
      if (row->right < right || row->rgba != rgba)
         return 0;
   }
   return rgba | 0xff000000;
}

static unsigned
native_constant_filter_rects(const struct native_color_snapshot *snapshot,
                             const struct pipe_scissor_state *box,
                             const double origin[2], const int direction[2], unsigned halo,
                             struct native_constant_filter_rect rects[native_constant_max_rects])
{
   unsigned count = 0, filled = 0;
   unsigned left[64], right[64];
   unsigned step = native_constant_draw_block;
   while (DIV_ROUND_UP(box->maxx - box->minx, step) > ARRAY_SIZE(left))
      step *= 2;
   const unsigned ncols = DIV_ROUND_UP(box->maxx - box->minx, step);
   for (unsigned col = 0; col < ncols; col++) {
      const unsigned x0 = box->minx + col * step, x1 = MIN2(box->maxx, x0 + step);
      const double a = origin[0] + direction[0] * (double)x0;
      const double b = origin[0] + direction[0] * (double)x1;
      left[col] = CLAMP(floor(MIN2(a, b)) - halo, 0.0, snapshot->classifier.width);
      right[col] = CLAMP(ceil(MAX2(a, b)) + halo, 0.0, snapshot->classifier.width);
   }
   for (unsigned y0 = box->miny; y0 < box->maxy; y0 += step) {
      const unsigned y1 = MIN2(box->maxy, y0 + step);
      const double a = origin[1] + direction[1] * (double)y0;
      const double b = origin[1] + direction[1] * (double)y1;
      const unsigned top = CLAMP(floor(MIN2(a, b)) - 2.0, 0.0, snapshot->classifier.height);
      const unsigned bottom = CLAMP(ceil(MAX2(a, b)) + 2.0, 0.0, snapshot->classifier.height);
      uint32_t colors[ARRAY_SIZE(left)];
      for (unsigned col = 0; col < ncols; col++)
         colors[col] = native_constant_filter_color(snapshot, left[col], top, right[col], bottom);

      for (unsigned col = 0; col < ncols;) {
         unsigned start = col++;
         uint32_t color = colors[start];
         while (col < ncols && colors[col] == color)
            col++;

         unsigned x0 = box->minx + start * step, x1 = MIN2(box->maxx, box->minx + col * step);
         if (!color)
            continue;
         unsigned match = 0;
         while (match < count &&
                !(rects[match].box.minx == x0 && rects[match].box.maxx == x1 &&
                  rects[match].box.maxy == y0 && rects[match].rgba == color))
            match++;

         if (match < count) {
            rects[match].box.maxy = y1;
         } else {
            if (count == native_constant_max_rects)
               continue;
            rects[count++] = (struct native_constant_filter_rect){{x0, y0, x1, y1}, color};
         }
         filled += (x1 - x0) * (y1 - y0);
      }
   }
   const unsigned area = (box->maxx - box->minx) * (box->maxy - box->miny);
   return filled * 4 >= area ? count : 0;
}

static struct native_constant_filter_pass *
native_constant_filter_pass_create(struct native_screen *screen)
{
   struct native_constant_filter_pass *pass = calloc(1, sizeof(*pass));
   if (!pass)
      return NULL;

   const size_t bytes = align(native_constant_vertex_stride * render_slots, page_size);
   if (native_create_resource_bo_locked(screen, &pass->vertex.bo, bytes,
                                        DRM_PVR_BO_ALLOW_CPU_USERSPACE_ACCESS)) {
      free(pass);
      return NULL;
   }
   pass->vertex.base.width0 = bytes;
   pass->vertex.base.target = PIPE_BUFFER;
   pass->vertex.base.bind = PIPE_BIND_VERTEX_BUFFER;

   nir_builder vs = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, pco_nir_options(),
                                                   "PowerVR constant filter vertex");
   nir_variable *xy_input = nir_create_variable_with_location(vs.shader, nir_var_shader_in,
                                                              VERT_ATTRIB_GENERIC0, glsl_vec2_type());
   nir_variable *position = nir_create_variable_with_location(vs.shader, nir_var_shader_out,
                                                              VARYING_SLOT_POS, glsl_vec4_type());
   nir_variable *color_input = nir_create_variable_with_location(vs.shader, nir_var_shader_in,
                                                                 VERT_ATTRIB_GENERIC0 + 1, glsl_vec4_type());
   nir_variable *color_out = nir_create_variable_with_location(vs.shader, nir_var_shader_out,
                                                               VARYING_SLOT_VAR0, glsl_vec4_type());
   color_out->data.interpolation = INTERP_MODE_FLAT;
   nir_def *xy = nir_load_var(&vs, xy_input);
   nir_store_var(&vs, position, nir_vec4(&vs, nir_channel(&vs, xy, 0), nir_channel(&vs, xy, 1),
                                         nir_imm_float(&vs, 0), nir_imm_float(&vs, 1)), 0xf);
   nir_store_var(&vs, color_out, nir_load_var(&vs, color_input), 0xf);

   nir_builder fs = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, pco_nir_options(),
                                                   "PowerVR constant filter fragment");
   nir_variable *varying = nir_create_variable_with_location(fs.shader, nir_var_shader_in,
                                                             VARYING_SLOT_VAR0, glsl_vec4_type());
   varying->data.interpolation = INTERP_MODE_FLAT;
   nir_variable *output = nir_create_variable_with_location(fs.shader, nir_var_shader_out,
                                                            FRAG_RESULT_DATA0, glsl_vec4_type());
   nir_store_var(&fs, output, nir_load_var(&fs, varying), 0xf);
   static const struct native_vertex_elements elements = {
      .formats = {[VERT_ATTRIB_GENERIC0] = PIPE_FORMAT_R32G32_FLOAT,
                  [VERT_ATTRIB_GENERIC0 + 1] = PIPE_FORMAT_R8G8B8A8_UNORM},
      .attrs = {
         {.stride = sizeof(struct native_constant_filter_vertex), .dwords = 2},
         {.offset = offsetof(struct native_constant_filter_vertex, rgba),
          .stride = sizeof(struct native_constant_filter_vertex), .dwords = 1},
      },
      .count = 2, .dwords = 3,
   };
   pass->ctx = (struct native_context){
      .sample_mask = UINT32_MAX, .has_viewport = true,
      .vertices = {&pass->vertex.base}, .elements = &elements,
      .vs = vs.shader, .fs = fs.shader,
   };
   return pass;
}

static unsigned
native_constant_filter_vertices(struct native_constant_filter_vertex *vertex,
                                const struct native_constant_filter_rect *rects, unsigned rect_count,
                                unsigned width, unsigned height)
{
   unsigned count = 0;
   const float sx = 2.0f / width, sy = 2.0f / height;
   for (unsigned i = 0; i < rect_count; i++) {
      const struct native_constant_filter_rect *r = &rects[i];
      if (!r->rgba)
         continue;
      const float x0 = r->box.minx * sx - 1.0f, x1 = r->box.maxx * sx - 1.0f;
      const float y0 = r->box.miny * sy - 1.0f, y1 = r->box.maxy * sy - 1.0f;
      const struct native_constant_filter_vertex quad[] = {
         {{x0, y0}, r->rgba}, {{x1, y0}, r->rgba}, {{x0, y1}, r->rgba},
         {{x0, y1}, r->rgba}, {{x1, y0}, r->rgba}, {{x1, y1}, r->rgba},
      };
      memcpy(vertex + count, quad, sizeof(quad));
      count += ARRAY_SIZE(quad);
   }
   return count;
}

#endif
