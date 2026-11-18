/* Copyright (c) 2026 Shawn Chain */
/* SPDX-License-Identifier: MIT */
#ifndef PVR_NATIVE_SCREEN_H
#define PVR_NATIVE_SCREEN_H

#include "compiler/shader_enums.h"

struct pipe_context;
struct pipe_resource;
struct pipe_screen;
struct renderonly;

/* Internal Gallium bring-up for linear RGBA8 clears, maps and triangle lists. */
struct pipe_screen *pvr_native_create_screen(int fd);
struct pipe_screen *pvr_native_create_screen_renderonly(int fd, struct renderonly *ro);

/* Read the GPU address of a native tessellation buffer. */
uint64_t pvr_native_tess_buffer_address(struct pipe_context *ctx, struct pipe_resource *buffer);

/* Run the count or emit pass on a buffer containing struct poly_tess_params. */
bool pvr_native_run_tessellator(struct pipe_context *ctx, enum tess_primitive_mode domain,
                              bool emit, struct pipe_resource *params, unsigned patches);

#endif
