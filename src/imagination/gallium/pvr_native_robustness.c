/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 Shawn Chain */

#include "main/mtypes.h"
#include "pipe/p_screen.h"
#include "state_tracker/st_extensions.h"

#include <string.h>

void __real_st_init_extensions(struct pipe_screen *, struct gl_constants *,
                               struct gl_extensions *, struct st_config_options *,
                               gl_api);
void __wrap_st_init_extensions(struct pipe_screen *, struct gl_constants *,
                               struct gl_extensions *, struct st_config_options *,
                               gl_api);

void
__wrap_st_init_extensions(struct pipe_screen *screen,
                          struct gl_constants *consts,
                          struct gl_extensions *extensions,
                          struct st_config_options *options,
                          gl_api api)
{
   __real_st_init_extensions(screen, consts, extensions, options, api);

   /* Expej reports device loss through the context reset callback.
    * The stronger robust buffer-access behavior is a separate capability.
    */
   if (api != API_OPENGLES && screen->caps.device_reset_status_query &&
       screen->get_device_vendor &&
       !strcmp(screen->get_device_vendor(screen), "Imagination Technologies"))
      extensions->KHR_robustness = true;
}
