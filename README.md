# PVSlangRuntime

Metal runtime for rendering compiled Slang presets in Provenance, iFly and iCube. It accepts caller-owned Metal textures and command buffers. The package contains the shader models, render passes and Metal resources.

Run `swift test` on a Mac with a Metal device to exercise the single-pass, multipass and render-target budget fixtures. Tagged SwiftPM versions use the published XCFramework. Set `PV_BUILD_FROM_SOURCE=1` to build a tag from source.

The runtime includes code from OpenEmu-Shaders. The framework resource bundle includes the OpenEmu and Provenance notices.
