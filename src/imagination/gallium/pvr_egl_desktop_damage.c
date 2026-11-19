/*
 * Copyright (c) 2026 Shawn Chain
 * SPDX-License-Identifier: MIT
 */

/* Scoped EGL interposer for the Plasma Wayland desktop shell. */
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Thread_local unsigned draw_number;
static bool scoped;
static _Thread_local EGLDisplay recorded_display;
static _Thread_local EGLSurface recorded_surface;
static _Thread_local EGLContext recorded_context;
static _Thread_local struct draw_frame {
    char *prefix[2];
    size_t prefix_size[2];
    EGLint bounds[4];
    int has_bounds;
} current, previous;
static _Thread_local float positions[4][2];
static _Thread_local float projection[16];
static _Thread_local int have_positions, have_projection;

/* Do not inherit the desktop-shell interposer when launching applications. */
__attribute__((constructor)) static void scope_preload(void)
{
    const char *preload = getenv("LD_PRELOAD");
    Dl_info info;
    if (preload && dladdr((void *)scope_preload, &info) &&
        !strcmp(preload, info.dli_fname)) {
        scoped = true;
        unsetenv("LD_PRELOAD");
    }
}

typedef __eglMustCastToProperFunctionPointerType (*proc_getter)(const char *);
static proc_getter real_get_proc(void)
{
    return (proc_getter)dlsym(RTLD_NEXT, "eglGetProcAddress");
}

#define GL_PROC(type, name) type name = (type)real_get_proc()(#name)

static bool target(EGLDisplay display, EGLSurface surface, EGLContext context)
{
    const char *session = getenv("XDG_SESSION_TYPE");
    if (!scoped || !session || strcmp(session, "wayland") ||
        display == EGL_NO_DISPLAY || surface == EGL_NO_SURFACE ||
        context == EGL_NO_CONTEXT)
        return false;

    PFNEGLQUERYSURFACEPROC query_surface = (PFNEGLQUERYSURFACEPROC)dlsym(RTLD_NEXT, "eglQuerySurface");
    EGLint width, height;
    if (!query_surface || !query_surface(display, surface, EGL_WIDTH, &width) ||
        !query_surface(display, surface, EGL_HEIGHT, &height) ||
        width != 3840 || height != 2160)
        return false;

    proc_getter get_proc = real_get_proc();
    PFNGLGETSTRINGPROC get_string = get_proc ? (PFNGLGETSTRINGPROC)get_proc("glGetString") : NULL;
    const char *renderer = get_string ? (const char *)get_string(GL_RENDERER) : NULL;
    return renderer && !strncmp(renderer, "Expej v", strlen("Expej v"));
}

static void frame_reset(struct draw_frame *frame)
{
    free(frame->prefix[0]);
    free(frame->prefix[1]);
    *frame = (struct draw_frame){0};
}

static void uniforms(FILE *snapshot, GLuint program, GLint active)
{
    GL_PROC(PFNGLGETACTIVEUNIFORMPROC, glGetActiveUniform);
    GL_PROC(PFNGLGETUNIFORMLOCATIONPROC, glGetUniformLocation);
    GL_PROC(PFNGLGETUNIFORMFVPROC, glGetUniformfv);
    GL_PROC(PFNGLGETUNIFORMIVPROC, glGetUniformiv);
    GL_PROC(PFNGLGETINTEGERVPROC, glGetIntegerv);
    GL_PROC(PFNGLACTIVETEXTUREPROC, glActiveTexture);
    for (GLint i = 0; i < active; i++) {
        GLchar name[128];
        GLint array;
        GLenum type;
        glGetActiveUniform(program, i, sizeof(name), NULL, &array, &type, name);
        GLint location = glGetUniformLocation(program, name);
        if (location < 0 || array != 1) {
            fprintf(snapshot, "uniform %s unsupported\n", name);
            continue;
        }
        if (type == GL_SAMPLER_2D) {
            GLint unit, old_unit, tex;
            glGetUniformiv(program, location, &unit);
            glGetIntegerv(GL_ACTIVE_TEXTURE, &old_unit);
            glActiveTexture(GL_TEXTURE0 + unit);
            glGetIntegerv(GL_TEXTURE_BINDING_2D, &tex);
            glActiveTexture(old_unit);
            fprintf(snapshot, "sampler %s %d %d\n", name, unit, tex);
            continue;
        }
        unsigned size = type == GL_FLOAT_MAT4 ? 16 : type == GL_FLOAT_VEC4 ? 4 :
                        type == GL_FLOAT_VEC3 ? 3 : type == GL_FLOAT_VEC2 ? 2 :
                        type == GL_FLOAT ? 1 : 0;
        fprintf(snapshot, "uniform %s %x", name, type);
        if (size) {
            GLfloat values[16];
            glGetUniformfv(program, location, values);
            if (draw_number == 3 && type == GL_FLOAT_MAT4) {
                if (have_projection == 0)
                    memcpy(projection, values, sizeof(projection));
                have_projection++;
            }
            for (unsigned j = 0; j < size; j++)
                fprintf(snapshot, " %a", (double)values[j]);
        }
        fputc('\n', snapshot);
    }
}

static void attribute(FILE *snapshot, GLuint program, GLuint index,
                      GLint first, GLsizei count, GLuint original)
{
    GL_PROC(PFNGLGETACTIVEATTRIBPROC, glGetActiveAttrib);
    GL_PROC(PFNGLGETATTRIBLOCATIONPROC, glGetAttribLocation);
    GL_PROC(PFNGLGETVERTEXATTRIBIVPROC, glGetVertexAttribiv);
    GL_PROC(PFNGLGETVERTEXATTRIBPOINTERVPROC, glGetVertexAttribPointerv);
    GL_PROC(PFNGLMAPBUFFERRANGEPROC, glMapBufferRange);
    GL_PROC(PFNGLUNMAPBUFFERPROC, glUnmapBuffer);
    GL_PROC(PFNGLBINDBUFFERPROC, glBindBuffer);
    GLchar name[128];
    GLint array;
    GLenum type;
    glGetActiveAttrib(program, index, sizeof(name), NULL, &array, &type, name);
    GLint location = glGetAttribLocation(program, name);
    if (location < 0 || array != 1)
        return;
    GLint enabled, buffer, size, stride, storage;
    void *ptr = NULL;
    glGetVertexAttribiv(location, GL_VERTEX_ATTRIB_ARRAY_ENABLED, &enabled);
    glGetVertexAttribiv(location, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, &buffer);
    glGetVertexAttribiv(location, GL_VERTEX_ATTRIB_ARRAY_SIZE, &size);
    glGetVertexAttribiv(location, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &stride);
    glGetVertexAttribiv(location, GL_VERTEX_ATTRIB_ARRAY_TYPE, &storage);
    glGetVertexAttribPointerv(location, GL_VERTEX_ATTRIB_ARRAY_POINTER, &ptr);
    fprintf(snapshot, "attribute %s %d %d %d %d %x %lu\n",
            name, enabled, buffer, size, stride, storage, (unsigned long)(uintptr_t)ptr);
    if (!enabled || !buffer || size < 1 || size > 4 || count < 1 || count > 64)
        return;
    unsigned scalar = storage == GL_FLOAT ? 4 : storage == GL_UNSIGNED_BYTE ? 1 : 0;
    if (!scalar)
        return;
    unsigned width = scalar * size;
    if (!stride)
        stride = width;
    GLintptr offset = (uintptr_t)ptr + (size_t)first * stride;
    GLsizeiptr bytes = (count - 1) * (size_t)stride + width;
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    const uint8_t *data = glMapBufferRange(GL_ARRAY_BUFFER, offset, bytes, GL_MAP_READ_BIT);
    if (data) {
        if (draw_number == 3 && !strcmp(name, "qt_VertexPosition") &&
            count == 4 && size == 2 && storage == GL_FLOAT) {
            for (GLsizei i = 0; i < count; i++)
                memcpy(positions[i], data + i * (size_t)stride, sizeof(positions[i]));
            have_positions = 1;
        }
        for (GLsizei i = 0; i < count; i++) {
            const uint8_t *element = data + i * (size_t)stride;
            fputs("vertex", snapshot);
            for (GLint c = 0; c < size; c++) {
                if (storage == GL_FLOAT) {
                    float v;
                    memcpy(&v, element + c * scalar, sizeof(v));
                    fprintf(snapshot, " %a", (double)v);
                } else {
                    fprintf(snapshot, " %02x", element[c]);
                }
            }
            fputc('\n', snapshot);
        }
        glUnmapBuffer(GL_ARRAY_BUFFER);
    }
    glBindBuffer(GL_ARRAY_BUFFER, original);
}

static bool index_range(FILE *snapshot, const void *offset, GLenum type, GLint *first, GLsizei *count)
{
    unsigned scalar = type == GL_UNSIGNED_SHORT ? 2 : type == GL_UNSIGNED_INT ? 4 :
                      type == GL_UNSIGNED_BYTE ? 1 : 0;
    if (!scalar || *count < 1 || *count > 64)
        return 0;
    GL_PROC(PFNGLGETINTEGERVPROC, glGetIntegerv);
    GL_PROC(PFNGLMAPBUFFERRANGEPROC, glMapBufferRange);
    GL_PROC(PFNGLUNMAPBUFFERPROC, glUnmapBuffer);
    GLint buffer;
    glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &buffer);
    if (!buffer)
        return 0;
    const uint8_t *data = glMapBufferRange(GL_ELEMENT_ARRAY_BUFFER, (uintptr_t)offset,
                                           *count * scalar, GL_MAP_READ_BIT);
    if (!data)
        return 0;
    uint32_t low = UINT32_MAX, high = 0;
    fputs("indices", snapshot);
    for (GLsizei i = 0; i < *count; i++) {
        uint32_t index = 0;
        memcpy(&index, data + i * scalar, scalar);
        fprintf(snapshot, " %u", index);
        if (index < low)
            low = index;
        if (index > high)
            high = index;
    }
    fputc('\n', snapshot);
    glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);
    if (high >= INT32_MAX || high - low >= 64)
        return 0;
    *first = low;
    *count = high - low + 1;
    return 1;
}

static void project(void)
{
    if (!have_positions || have_projection != 1)
        return;
    GL_PROC(PFNGLGETINTEGERVPROC, glGetIntegerv);
    GL_PROC(PFNGLISENABLEDPROC, glIsEnabled);
    GLint viewport[4], scissor[4];
    glGetIntegerv(GL_VIEWPORT, viewport);
    if (!glIsEnabled(GL_SCISSOR_TEST) || viewport[0] || viewport[1] ||
        viewport[2] != 3840 || viewport[3] != 2160)
        return;
    glGetIntegerv(GL_SCISSOR_BOX, scissor);
    double low_x = 3840, low_y = 2160, high_x = 0, high_y = 0;
    for (int i = 0; i < 4; i++) {
        double x = positions[i][0], y = positions[i][1];
        double w = projection[3] * x + projection[7] * y + projection[15];
        if (!(w > 0) || !isfinite(w))
            return;
        double px = ((projection[0] * x + projection[4] * y + projection[12]) / w + 1) * 1920;
        double py = ((projection[1] * x + projection[5] * y + projection[13]) / w + 1) * 1080;
        if (!(px >= 0 && px <= 3840 && py >= 0 && py <= 2160))
            return;
        low_x = fmin(low_x, px);
        low_y = fmin(low_y, py);
        high_x = fmax(high_x, px);
        high_y = fmax(high_y, py);
    }
    current.bounds[0] = fmax(scissor[0], floor(low_x) - 1);
    current.bounds[1] = fmax(scissor[1], floor(low_y) - 1);
    current.bounds[2] = fmin(scissor[0] + scissor[2], ceil(high_x) + 1);
    current.bounds[3] = fmin(scissor[1] + scissor[3], ceil(high_y) + 1);
    current.has_bounds = current.bounds[0] < current.bounds[2] &&
                         current.bounds[1] < current.bounds[3];
}

static void draw(GLenum mode, GLint first, GLsizei count, GLenum indices, const void *offset)
{
    if (!scoped || recorded_surface == EGL_NO_SURFACE)
        return;
    PFNEGLGETCURRENTCONTEXTPROC context = (PFNEGLGETCURRENTCONTEXTPROC)dlsym(RTLD_NEXT, "eglGetCurrentContext");
    PFNEGLGETCURRENTSURFACEPROC surface = (PFNEGLGETCURRENTSURFACEPROC)dlsym(RTLD_NEXT, "eglGetCurrentSurface");
    if (!context || !surface || context() != recorded_context || surface(EGL_DRAW) != recorded_surface)
        return;
    GL_PROC(PFNGLGETINTEGERVPROC, glGetIntegerv);
    GL_PROC(PFNGLGETPROGRAMIVPROC, glGetProgramiv);
    GL_PROC(PFNGLISENABLEDPROC, glIsEnabled);
    GLint program, fb, original;
    glGetIntegerv(GL_CURRENT_PROGRAM, &program);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &fb);
    glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &original);
    unsigned draw_idx = draw_number++;
    if (draw_idx > 2 || !program || fb || mode != GL_TRIANGLE_STRIP || count != 4)
        return;
    char *data = NULL;
    size_t size = 0;
    FILE *snapshot = open_memstream(&data, &size);
    if (!snapshot)
        return;
    fprintf(snapshot, "%x %d %x %d %u %u %u\n", mode, count, indices, program,
            glIsEnabled(GL_BLEND), glIsEnabled(GL_DEPTH_TEST), glIsEnabled(GL_SCISSOR_TEST));
    if (indices && !index_range(snapshot, offset, indices, &first, &count)) {
        fclose(snapshot);
        free(data);
        return;
    }
    GLint active, attributes;
    glGetProgramiv(program, GL_ACTIVE_UNIFORMS, &active);
    glGetProgramiv(program, GL_ACTIVE_ATTRIBUTES, &attributes);
    if (draw_idx == 2)
        have_positions = have_projection = 0;
    uniforms(snapshot, program, active);
    for (GLint i = 0; i < attributes; i++)
        attribute(snapshot, program, i, first, count, original);
    fclose(snapshot);
    if (draw_idx == 2) {
        free(data);
        project();
    } else {
        current.prefix[draw_idx] = data;
        current.prefix_size[draw_idx] = size;
    }
}

void GL_APIENTRY glDrawArrays(GLenum mode, GLint first, GLsizei count)
{
    proc_getter get_proc = real_get_proc();
    PFNGLDRAWARRAYSPROC real = get_proc ? (PFNGLDRAWARRAYSPROC)get_proc("glDrawArrays") : NULL;
    if (real) {
        draw(mode, first, count, 0, NULL);
        real(mode, first, count);
    }
}

void GL_APIENTRY glDrawElements(GLenum mode, GLsizei count, GLenum type, const void *offset)
{
    proc_getter get_proc = real_get_proc();
    PFNGLDRAWELEMENTSPROC real = get_proc ? (PFNGLDRAWELEMENTSPROC)get_proc("glDrawElements") : NULL;
    if (real) {
        draw(mode, 0, count, type, offset);
        real(mode, count, type, offset);
    }
}

__eglMustCastToProperFunctionPointerType EGLAPIENTRY eglGetProcAddress(const char *name)
{
    if (scoped && !strcmp(name, "glDrawArrays"))
        return (__eglMustCastToProperFunctionPointerType)glDrawArrays;
    if (scoped && !strcmp(name, "glDrawElements"))
        return (__eglMustCastToProperFunctionPointerType)glDrawElements;
    proc_getter get_proc = real_get_proc();
    return get_proc ? get_proc(name) : NULL;
}

EGLBoolean EGLAPIENTRY eglSwapBuffers(EGLDisplay display, EGLSurface surface)
{
    PFNEGLSWAPBUFFERSPROC swap = (PFNEGLSWAPBUFFERSPROC)dlsym(RTLD_NEXT, "eglSwapBuffers");
    if (!swap)
        return EGL_FALSE;

    PFNEGLGETCURRENTCONTEXTPROC get_context = (PFNEGLGETCURRENTCONTEXTPROC)dlsym(RTLD_NEXT, "eglGetCurrentContext");
    EGLContext context = get_context ? get_context() : EGL_NO_CONTEXT;
    bool eligible = target(display, surface, context);
    if (!eligible || display != recorded_display || surface != recorded_surface ||
        context != recorded_context) {
        frame_reset(&current);
        frame_reset(&previous);
        draw_number = 0;
        recorded_display = eligible ? display : EGL_NO_DISPLAY;
        recorded_surface = eligible ? surface : EGL_NO_SURFACE;
        recorded_context = eligible ? context : EGL_NO_CONTEXT;
        return swap(display, surface);
    }

    /* The first two draws describe the desktop background. This scoped
     * heuristic compares sampler bindings, without tracking texture writes.
     * A changed prefix or an incomplete frame uses full damage.
     */
    bool similar = draw_number == 3 && previous.has_bounds && current.has_bounds;
    for (unsigned i = 0; i < 2 && similar; i++) {
        similar = current.prefix[i] && previous.prefix[i] &&
                  current.prefix_size[i] == previous.prefix_size[i] &&
                  !memcmp(current.prefix[i], previous.prefix[i], current.prefix_size[i]);
    }

    proc_getter get_proc = real_get_proc();
    PFNEGLSWAPBUFFERSWITHDAMAGEKHRPROC damage =
        similar && get_proc ? (PFNEGLSWAPBUFFERSWITHDAMAGEKHRPROC)get_proc("eglSwapBuffersWithDamageKHR") : NULL;
    EGLBoolean ok;
    if (damage) {
        EGLint rect[4];
        rect[0] = fmin(previous.bounds[0], current.bounds[0]);
        rect[1] = fmin(previous.bounds[1], current.bounds[1]);
        rect[2] = fmax(previous.bounds[2], current.bounds[2]) - rect[0];
        rect[3] = fmax(previous.bounds[3], current.bounds[3]) - rect[1];
        ok = damage(display, surface, rect, 1);
    } else {
        ok = swap(display, surface);
    }

    frame_reset(&previous);
    previous = current;
    previous.has_bounds &= ok && draw_number == 3;
    current = (struct draw_frame){0};
    draw_number = 0;
    return ok;
}
