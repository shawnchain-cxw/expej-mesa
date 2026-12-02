.. Copyright (c) 2026 Shawn Chain (Expej documentation)

`Mesa <https://mesa3d.org>`_ - The 3D Graphics Library
======================================================

Expej on A733
-------------

Expej is pronounced like "X-page". It is an open-source GPU driver for the
A733 (PowerVR BXM-4-64), built on this Mesa tree.

The Expej packaging repository documents how to install the PowerVR kernel
module and the Vulkan, OpenGL and GLES Debian packages on a stock A733 image.
`English <https://github.com/shawnchain-cxw/expej-packaging/blob/main/README.md#install-on-a733>`_ ·
`简体中文 <https://github.com/shawnchain-cxw/expej-packaging/blob/main/README.zh-CN.md#在-a733-上安装>`_


Source
------

This repository lives at https://gitlab.freedesktop.org/mesa/mesa.
Other repositories are likely forks, and code found there is not supported.


Build & install
---------------

You can find more information in our documentation (`docs/install.rst
<https://docs.mesa3d.org/install.html>`_), but the recommended way is to use
Meson (`docs/meson.rst <https://docs.mesa3d.org/meson.html>`_):

.. code-block:: sh

  $ meson setup build
  $ ninja -C build/
  $ sudo ninja -C build/ install

Support
-------

Many Mesa devs hang on IRC; if you're not sure which channel is
appropriate, you should ask your question on `OFTC's #dri-devel
<irc://irc.oftc.net/dri-devel>`_, someone will redirect you if
necessary.
Remember that not everyone is in the same timezone as you, so it might
take a while before someone qualified sees your question.
To figure out who you're talking to, or which nick to ping for your
question, check out `Who's Who on IRC
<https://dri.freedesktop.org/wiki/WhosWho/>`_.

The next best option is to ask your question in an email to the
mailing lists: `mesa-dev\@lists.freedesktop.org
<https://lists.freedesktop.org/mailman/listinfo/mesa-dev>`_


Bug reports
-----------

If you think something isn't working properly, please file a bug report
(`docs/bugs.rst <https://docs.mesa3d.org/bugs.html>`_).


Contributing
------------

Contributions are welcome, and step-by-step instructions can be found in our
documentation (`docs/submittingpatches.rst
<https://docs.mesa3d.org/submittingpatches.html>`_).

Note that Mesa uses gitlab for patches submission, review and discussions.
