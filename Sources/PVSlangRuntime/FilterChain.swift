// Copyright (c) 2022, OpenEmu Team
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//     * Redistributions of source code must retain the above copyright
//       notice, this list of conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//     * Neither the name of the OpenEmu Team nor the
//       names of its contributors may be used to endorse or promote products
//       derived from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY OpenEmu Team ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL OpenEmu Team BE LIABLE FOR ANY
// DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
// ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import Foundation
import Metal
import MetalKit
import os.log

// swiftlint:disable type_body_length
public final class FilterChain {
    private static let signpostLog = OSLog(subsystem: "org.provenance-emu.provenance", category: .pointsOfInterest)
    enum InitError: CustomNSError {
        case invalidSamplerState
        /// A compiled shader/preset is malformed or exceeds fixed-capacity limits
        /// (too many passes, LUTs, or parameters). Thrown so callers can skip the
        /// filter gracefully instead of trapping on an out-of-bounds access.
        case invalidShader
        case allocationFailed
        case invalidLUT(String)
        case invalidOutputFormat

        // These diagnostics are recorded by the preset catalog validator.
        static let errorDomain = "PVSlangRuntime.FilterChain.InitError"

        var errorCode: Int {
            switch self {
            case .invalidSamplerState: 0
            case .invalidShader: 1
            case .allocationFailed: 2
            case .invalidLUT: 3
            case .invalidOutputFormat: 4
            }
        }
    }

    private let device: MTLDevice
    private let library: MTLLibrary
    private let loader: MTKTextureLoader

    private var vertex = [
        Vertex(position: simd_float4(x: 0, y: 1, z: 0, w: 1), texCoord: simd_float2(x: 0, y: 1)),
        Vertex(position: simd_float4(x: 1, y: 1, z: 0, w: 1), texCoord: simd_float2(x: 1, y: 1)),
        Vertex(position: simd_float4(x: 0, y: 0, z: 0, w: 1), texCoord: simd_float2(x: 0, y: 0)),
        Vertex(position: simd_float4(x: 1, y: 0, z: 0, w: 1), texCoord: simd_float2(x: 1, y: 0)),
    ]
    private var vertexFlipped = [
        Vertex(position: simd_float4(x: 0, y: 1, z: 0, w: 1), texCoord: simd_float2(x: 0, y: 0)),
        Vertex(position: simd_float4(x: 0, y: 0, z: 0, w: 1), texCoord: simd_float2(x: 0, y: 1)),
        Vertex(position: simd_float4(x: 1, y: 1, z: 0, w: 1), texCoord: simd_float2(x: 1, y: 0)),
        Vertex(position: simd_float4(x: 1, y: 0, z: 0, w: 1), texCoord: simd_float2(x: 1, y: 1)),
    ]
    let vertexSizeBytes: Int

    private var samplers: SamplerFilterArray<MTLSamplerState>

    public var hasShader: Bool = false

    private var frameCount: UInt = 0
    private var passCount: Int = 0
    private var lastPassIndex: Int = 0
    private var historyCount: Int = 0

    /// The OriginalHistory(N) semantic
    private var historyTextures = [Texture](repeating: .init(), count: Constants.maxFrameHistory + 1)

    private struct OutputFrame {
        var viewport: MTLViewport
        var outputSize: TextureSize

        init() {
            viewport = .init()
            outputSize = .init()
        }
    }

    private var outputFrame: OutputFrame = .init()

    private struct Pass {
        var format = MTLPixelFormat.bgra8Unorm
        var buffers = [MTLBuffer?](repeating: nil, count: Constants.maxConstantBuffers)
        var vBuffers = [MTLBuffer?](
            repeating: nil,
            count: Constants.maxConstantBuffers
        ) // array used for vertex binding
        var fBuffers = [MTLBuffer?](
            repeating: nil,
            count: Constants.maxConstantBuffers
        ) // array used for fragment binding
        var renderTarget = Texture()
        var feedbackTarget = Texture()
        var frameCount = UInt32(0)
        var frameCountMod = UInt32(0)
        var frameDirection = Int32(0)
        var bindings: ShaderPassBindings?
        var viewport = MTLViewport()
        var state: MTLRenderPipelineState?
        var hasFeedback = false
        var scaleX: ShaderPassScale?
        var scaleY: ShaderPassScale?
        var isScaled: Bool {
            scaleX != nil && scaleY != nil
        }

        /// The preset gives this pass a size in pixels on at least one axis.
        var hasAbsoluteSize: Bool {
            if case .absolute = scaleX { return true }
            if case .absolute = scaleY { return true }
            return false
        }

        func getOutputSize(viewport: CGSize, source: CGSize) -> CGSize {
            let width: CGFloat = switch scaleX {
            case let .source(scale):
                source.width * scale
            case let .absolute(size):
                Double(size)
            case let .viewport(scale):
                viewport.width * scale
            default:
                source.width
            }

            let height: CGFloat = switch scaleY {
            case let .source(scale):
                source.height * scale
            case let .absolute(size):
                Double(size)
            case let .viewport(scale):
                viewport.height * scale
            default:
                source.height
            }

            return CGSize(width: width.rounded(), height: height.rounded())
        }
    }

    private var pass = [Pass](repeating: .init(), count: Constants.maxShaderPasses)
    private var luts = [Texture](repeating: .init(), count: Constants.maxTextures)

    /// Expected texture bindings (binding index, semantic name) per pass, built at load time for diagnostics
    private var expectedTextureBindingsPerPass: [[(Int, String)]] = []

    private var shaderFrameReady = false
    private var fallbackTexture: MTLTexture?
    private var renderTargetsNeedResize = true
    private var historyNeedsInit = false
    private var historyPixelFormat: MTLPixelFormat = .invalid

    public private(set) var sourceRect = CGRect.zero

    private var aspectSize = CGSize.zero

    public private(set) var outputBounds = CGRect.zero

    public var frameDirection: Int = 1

    fileprivate struct OutputPipelines: Sendable {
        let standard: MTLRenderPipelineState
        let hdrBoosted: MTLRenderPipelineState?
        let hdrLinear: MTLRenderPipelineState?

        init(device: MTLDevice, library: MTLLibrary, pixelFormat: MTLPixelFormat) throws {
            standard = try FilterChain.makePipelineState(device, library, colorPixelFormat: pixelFormat)
            if pixelFormat == .rgba16Float {
                hdrBoosted = try FilterChain.makeHDRPipelineState(device, library, colorPixelFormat: pixelFormat)
                hdrLinear = try FilterChain.makeHDRPipelineState(
                    device, library, colorPixelFormat: pixelFormat, fragment: "basic_fragment_proj_tex_hdr_linear"
                )
            } else {
                hdrBoosted = nil
                hdrLinear = nil
            }
        }
    }

    private var outputPipelines: OutputPipelines
    private var outputColorPixelFormat: MTLPixelFormat
    private var lastPassProjection = simd_float4x4()
    private let maxTextureDimension2D: Int

    /// Controls how the last preset pass is presented.
    public var finalBlitPolicy: FinalBlitPolicy = .automatic {
        didSet { if finalBlitPolicy != oldValue { renderTargetsNeedResize = true } }
    }

    /// Transfer for raw frames and source fallbacks into a float attachment.
    public var sourceHDROutput: HDROutput = .boosted

    /// HDR transfer for ordinary RGBA8/BGRA8 artwork drawn into a float attachment.
    /// On 8-bit SDR targets, ordinary unorm artwork is gamma encoded, and sRGB
    /// texture sampling and attachment writes are accounted for automatically.
    /// Set to nil for linear values stored in an unorm texture. Float textures and
    /// sRGB formats already sampled as linear light pass through directly.
    public var artworkHDROutput: HDROutput? = .linear

    /// Transfer for shader output into a float attachment when using a final blit.
    public var shaderHDROutput: HDROutput = .boosted {
        didSet { if shaderHDROutput != oldValue { renderTargetsNeedResize = true } }
    }

    /// Diagnostics and compatibility controls supplied by the host.
    public var diagnostics = Diagnostics() {
        didSet {
            if diagnostics.forceOffscreenLastPass != oldValue.forceOffscreenLastPass { renderTargetsNeedResize = true }
        }
    }

    private var _rotation: Float = 0

    private var uniforms = Uniforms.empty
    private var uniformsNoRotate = Uniforms.empty

    /// One-shot logging guard
    private var didLogOnce: Bool = false

    /// De-duplicated error logging for shader-failure paths, so a per-frame
    /// failure logs once instead of flooding the console.
    private var loggedFilterFailures: Set<String> = []
    private func logFilterFailureOnce(_ message: String) {
        guard !loggedFilterFailures.contains(message) else { return }
        loggedFilterFailures.insert(message)
        os_log("%{public}@", log: OSLog(subsystem: "org.provenance-emu.provenance", category: "Shaders"), type: .error, message)
    }

    /// Used as a fallback image when a look-up texture cannot be loaded.
    private lazy var checkers: MTLTexture? = {
        // swiftlint:disable identifier_name
        let T0 = UInt32(0xFF00_0000)
        let T1 = UInt32(0xFFFF_FFFF)
        var checkerboard = [
            T0, T1, T0, T1, T0, T1, T0, T1,
            T1, T0, T1, T0, T1, T0, T1, T0,
            T0, T1, T0, T1, T0, T1, T0, T1,
            T1, T0, T1, T0, T1, T0, T1, T0,
            T0, T1, T0, T1, T0, T1, T0, T1,
            T1, T0, T1, T0, T1, T0, T1, T0,
            T0, T1, T0, T1, T0, T1, T0, T1,
            T1, T0, T1, T0, T1, T0, T1, T0,
        ]

        // Preferred path: an 8x8 checkerboard via CoreGraphics + the MetalKit
        // loader. Any of these can fail (CoreGraphics/loader), so don't force-
        // unwrap them in a property the render loop reads.
        if let ctx = CGContext(
            data: &checkerboard,
            width: 8,
            height: 8,
            bitsPerComponent: 8,
            bytesPerRow: 32,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedLast
                .rawValue
        ),
            let img = ctx.makeImage(),
            let tex = try? loader.newTexture(cgImage: img)
        {
            return tex
        }

        // Keep rendering with a known pixel if the loader fails but Metal can still allocate.
        logFilterFailureOnce("checkers fallback: CGImage/loader path failed; using 1x1 placeholder")
        return Self.makeFallbackTexture(device: device)
    }()

    static func makeFallbackTexture(device: MTLDevice) -> MTLTexture? {
        let td = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm,
            width: 1,
            height: 1,
            mipmapped: false
        )
        td.usage = [.shaderRead]
        #if os(macOS) || targetEnvironment(macCatalyst)
            td.storageMode = device.hasUnifiedMemory ? .shared : .managed
        #else
            td.storageMode = .shared
        #endif
        guard let texture = device.makeTexture(descriptor: td) else { return nil }
        var pixel: UInt32 = 0xFFFF_FFFF
        texture.replace(region: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0, withBytes: &pixel, bytesPerRow: 4)
        return texture
    }

    #if os(macOS)
        /// device behaviour
        private let deviceHasUnifiedMemory: Bool
    #endif

    // parameters state
    private var parameters = [Float](repeating: 0, count: Constants.maxParameters)
    private var parametersCount = 0
    private var parametersMap = [String: Int]()

    /// Immutable Metal resources that may be prepared off the render thread and reused.
    public struct InitialResources: Sendable {
        public let device: MTLDevice
        public let pixelFormat: MTLPixelFormat
        fileprivate let library: MTLLibrary
        fileprivate let outputPipelines: OutputPipelines
        fileprivate let samplers: SamplerFilterArray<MTLSamplerState>
    }

    /// Warms the runtime's blit pipelines and samplers for an attachment format.
    public static func prepare(device: MTLDevice, pixelFormat: MTLPixelFormat) throws -> InitialResources {
        guard pixelFormat != .invalid else { throw InitError.invalidOutputFormat }
        let library = try RuntimeLibrary.library(for: device, source: .shaders)
        return try InitialResources(
            device: device,
            pixelFormat: pixelFormat,
            library: library,
            outputPipelines: OutputPipelines(device: device, library: library, pixelFormat: pixelFormat),
            samplers: makeSamplers(device)
        )
    }

    /// Creates a chain with the default BGRA8 output.
    public convenience init(device: MTLDevice) throws {
        try self.init(resources: Self.prepare(device: device, pixelFormat: .bgra8Unorm))
    }

    /// Creates an independent chain using already prepared Metal resources.
    public init(resources: InitialResources) {
        device = resources.device
        maxTextureDimension2D = Self.textureLimit(for: resources.device)
        #if os(macOS)
            deviceHasUnifiedMemory = device.hasUnifiedMemory
        #endif
        library = resources.library
        loader = .init(device: device)
        outputColorPixelFormat = resources.pixelFormat
        outputPipelines = resources.outputPipelines
        samplers = resources.samplers
        vertexSizeBytes = MemoryLayout<Vertex>.stride * vertex.count

        rotation = 0
        setDefaultFilteringLinear(false)
    }

    // MARK: - Static helpers

    private static func makePipelineState(
        _ device: MTLDevice,
        _ library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat
    ) throws -> MTLRenderPipelineState {
        let vd = MTLVertexDescriptor()
        if let attr = vd.attributes[VertexAttribute.position.rawValue] {
            attr.offset = MemoryLayout<Vertex>.offset(of: \.position)!
            attr.format = .float4
            attr.bufferIndex = BufferIndex.positions.rawValue
        }
        if let attr = vd.attributes[VertexAttribute.texCoord.rawValue] {
            attr.offset = MemoryLayout<Vertex>.offset(of: \.texCoord)!
            attr.format = .float2
            attr.bufferIndex = BufferIndex.positions.rawValue
        }
        if let l = vd.layouts[BufferIndex.positions.rawValue] {
            l.stride = MemoryLayout<Vertex>.stride
        }

        let psd = MTLRenderPipelineDescriptor()
        psd.label = "Pipeline+No Alpha"

        if let ca = psd.colorAttachments[0] {
            ca.pixelFormat = colorPixelFormat // Match the current drawable's format
            ca.isBlendingEnabled = false
            ca.sourceAlphaBlendFactor = .sourceAlpha
            ca.sourceRGBBlendFactor = .sourceAlpha
            ca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            ca.destinationRGBBlendFactor = .oneMinusSourceAlpha
        }

        psd.vertexDescriptor = vd
        psd.vertexFunction = library.makeFunction(name: "basic_vertex_proj_tex")
        psd.fragmentFunction = library.makeFunction(name: "basic_fragment_proj_tex")

        return try device.makeRenderPipelineState(descriptor: psd)
    }

    private static func makeHDRPipelineState(
        _ device: MTLDevice,
        _ library: MTLLibrary,
        colorPixelFormat: MTLPixelFormat,
        fragment fragmentName: String = "basic_fragment_proj_tex_hdr"
    ) throws
        -> MTLRenderPipelineState
    {
        let psd = MTLRenderPipelineDescriptor()
        psd.label = "HDR Pipeline (\(fragmentName))"
        if let ca = psd.colorAttachments[0] {
            ca.pixelFormat = colorPixelFormat
            ca.isBlendingEnabled = false
        }
        let vd = MTLVertexDescriptor()
        if let pos = vd
            .attributes[0]
        {
            pos.offset = MemoryLayout<Vertex>.offset(of: \.position)!; pos.format = .float4; pos
                .bufferIndex = BufferIndex.positions.rawValue
        }
        if let tex = vd
            .attributes[1]
        {
            tex.offset = MemoryLayout<Vertex>.offset(of: \.texCoord)!; tex.format = .float2; tex
                .bufferIndex = BufferIndex.positions.rawValue
        }
        if let l = vd.layouts[BufferIndex.positions.rawValue] {
            l.stride = MemoryLayout<Vertex>.stride
        }
        psd.vertexDescriptor = vd
        psd.vertexFunction = library.makeFunction(name: "basic_vertex_proj_tex")
        psd.fragmentFunction = library.makeFunction(name: fragmentName)
        return try device.makeRenderPipelineState(descriptor: psd)
    }

    /// Changes the attachment format after its blit pipelines compile successfully.
    /// An already loaded preset retains the pass formats selected when it was compiled.
    @discardableResult
    public func setOutputPixelFormat(_ pixelFormat: MTLPixelFormat) -> Bool {
        guard pixelFormat != outputColorPixelFormat else { return true }
        guard pixelFormat != .invalid else { return false }
        do {
            let pipelines = try OutputPipelines(device: device, library: library, pixelFormat: pixelFormat)
            outputPipelines = pipelines
            outputColorPixelFormat = pixelFormat
            renderTargetsNeedResize = true
            return true
        } catch {
            logFilterFailureOnce("Unable to prepare shader output for pixel format \(pixelFormat): \(error)")
            return false
        }
    }

    /// Brightness and gamma for the final blit. Under the automatic policy, a non-neutral grade enables the blit.
    public var videoGrade: VideoGrade {
        get { VideoGrade(brightness: uniforms.brightness, gamma: uniforms.gamma) }
        set {
            let previouslyRequired = requiresFinalBlit
            uniforms.brightness = newValue.brightness
            uniforms.gamma = newValue.gamma
            if previouslyRequired != requiresFinalBlit { renderTargetsNeedResize = true }
        }
    }

    /// Sets the brightness multiplier and gamma used by the final blit.
    public func setVideoGrade(brightness: Float, gamma: Float) {
        videoGrade = VideoGrade(brightness: brightness, gamma: gamma)
    }

    /// Sets the EDR paper-white multiplier used by boosted HDR.
    public func setHDRPaperWhiteScale(_ scale: Float) {
        guard scale.isFinite, scale > 0 else { return }
        uniforms.hdrBoost = scale
    }

    private var requiresFinalBlit: Bool {
        if diagnostics.forceOffscreenLastPass { return true }
        switch finalBlitPolicy {
        case .always:
            return true
        case .whenPassRequiresBlit:
            return false
        case .automatic:
            return outputColorPixelFormat == .rgba16Float || uniforms.brightness != 1 || uniforms.gamma != 1
        }
    }

    private static func makeSamplers(_ device: MTLDevice) throws -> SamplerFilterArray<MTLSamplerState> {
        var samplers = [[MTLSamplerState?]](
            repeating: [MTLSamplerState?](
                repeating: nil,
                count: ShaderPassWrap.allCases.count
            ),
            count: ShaderPassFilter.allCases.count
        )
        let sd = MTLSamplerDescriptor()
        for i in ShaderPassWrap.allCases {
            var label = ""
            switch i {
            case .border:
                if #available(macOS 10.15, iOS 11, *) {
                    if device.supportsFamily(.apple1) {
                        label = "clamp_to_zero"
                        sd.sAddressMode = .clampToZero
                        break
                    }
                }
                if #available(macOS 10.12, iOS 14, *) {
                    label = "clamp_to_border"
                    sd.sAddressMode = .clampToBorderColor
                } else {
                    label = "clamp_to_zero"
                    sd.sAddressMode = .clampToZero
                }

            case .edge:
                label = "clamp_to_edge"
                sd.sAddressMode = .clampToEdge

            case .repeat:
                label = "repeat"
                sd.sAddressMode = .repeat

            case .mirroredRepeat:
                label = "mirrored_repeat"
                sd.sAddressMode = .mirrorRepeat
            }

            sd.tAddressMode = sd.sAddressMode
            sd.rAddressMode = sd.sAddressMode
            sd.minFilter = .linear
            sd.magFilter = .linear
            sd.label = "\(label) (linear)"
            if let ss = device.makeSamplerState(descriptor: sd) {
                samplers[.linear][i] = ss
            } else {
                throw InitError.invalidSamplerState
            }

            sd.minFilter = .nearest
            sd.magFilter = .nearest
            sd.label = label
            if let ss = device.makeSamplerState(descriptor: sd) {
                samplers[.nearest][i] = ss
            } else {
                throw InitError.invalidSamplerState
            }
        }

        // swiftlint:disable:next force_cast
        return samplers.map { $0.compactMap(\.self) } as! SamplerFilterArray<MTLSamplerState>
    }

    public var rotation: Float {
        get { _rotation }
        set {
            _rotation = newValue * 270

            uniformsNoRotate.projectionMatrix = .makeOrtho(left: 0, right: 1, top: 0, bottom: 1)

            let rot = simd_float4x4.makeRotated(z: (Float.pi * newValue) / 180.0)
            uniforms.projectionMatrix = rot * uniformsNoRotate.projectionMatrix
        }
    }

    /// Sets the default filtering mode when a shader pass leaves the value unspecified.
    ///
    /// - parameters:
    ///     - linear: `true` to use linear filtering
    public func setDefaultFilteringLinear(_ linear: Bool) {
        if linear {
            samplers[.unspecified] = samplers[.linear]
        } else {
            samplers[.unspecified] = samplers[.nearest]
        }
    }

    private func updateHistory() -> Bool {
        guard historyCount > 0 else { return true }

        if historyNeedsInit {
            return initHistory()
        } else {
            // shift history and move last texture into first position
            let tmp = historyTextures[historyCount]
            for k in (1 ... historyCount).reversed() {
                historyTextures[k] = historyTextures[k - 1]
            }
            historyTextures[0] = tmp
        }
        return true
    }

    /**
     * Take the raw visible game rect and turn it into a smaller rect
     * which is centered inside 'bounds' and has aspect ratio 'aspectSize'.
     * Currently we try to fill the window, but maybe someday we'll support fixed zooms.
     */
    private static func fitAspectRectIntoRect(aspectSize: CGSize, size: CGSize) -> CGRect {
        let wantAspect = aspectSize.width / aspectSize.height
        let viewAspect = size.width / size.height

        var minFactor: CGFloat
        var outRectSize: CGSize

        if viewAspect >= wantAspect {
            // Raw image is too wide (normal case), squish inwards
            minFactor = wantAspect / viewAspect
            outRectSize = .init(width: size.width * minFactor, height: size.height)
        } else {
            // Raw image is too tall, squish upwards
            minFactor = viewAspect / wantAspect
            outRectSize = .init(width: size.width, height: size.height * minFactor)
        }

        let outRect = CGRect(
            origin: .init(
                x: (size.width - outRectSize.width) / 2,
                y: (size.height - outRectSize.height) / 2
            ),
            size: outRectSize
        )

        // This is going into a Nearest Neighbor, so the edges should be on pixels!
        return outRect.integral
    }

    /// Where the output area starts inside the render target (Provenance draws the
    /// picture into a sub-rect of the drawable while a skin's frame is pending).
    public var outputOffset: CGPoint = .zero {
        didSet {
            if outputOffset != oldValue { resize() }
        }
    }

    /// An explicit drawable-pixel aperture overrides the default aspect fit and offset.
    public var outputRect: CGRect? {
        didSet { if outputRect != oldValue { resize() } }
    }

    private func resize() {
        let bounds = outputRect?.integral ?? Self.fitAspectRectIntoRect(aspectSize: aspectSize, size: drawableSize)
            .offsetBy(dx: outputOffset.x, dy: outputOffset.y)
        if outputBounds == bounds {
            return
        }

        outputBounds = bounds
        let size = outputBounds.size

        outputFrame.viewport = MTLViewport(
            originX: outputBounds.origin.x,
            originY: outputBounds.origin.y,
            width: size.width,
            height: size.height,
            znear: 0,
            zfar: 1
        )
        outputFrame.outputSize = .init(width: size.width, height: size.height)

        if hasShader {
            renderTargetsNeedResize = true
        }
    }

    public func setSourceRect(_ rect: CGRect, aspect: CGSize) {
        if sourceRect == rect, aspectSize == aspect {
            return
        }

        if sourceRect != rect {
            renderTargetsNeedResize = true
            historyNeedsInit = historyCount > 0
        }
        sourceRect = rect
        aspectSize = aspect
        resize()
    }

    public var drawableSize: CGSize = .zero {
        didSet {
            resize()
        }
    }

    /// A list of textures to be cleared before rendering begins.
    var _clearTextures = [MTLTexture]()

    private func clearTexturesWithCommandBuffer(_ commandBuffer: MTLCommandBuffer) -> Bool {
        guard !_clearTextures.isEmpty else { return true }

        var layouts: [(bytesPerRow: Int, bytesPerImage: Int)] = []
        var sizeMax = 0
        for texture in _clearTextures {
            guard let layout = Self.clearTextureLayout(
                width: texture.width, height: texture.height, bytesPerPixel: texture.pixelFormat.bytesPerPixel,
                maxBufferLength: device.maxBufferLength
            ) else { return false }
            layouts.append(layout)
            sizeMax = max(sizeMax, layout.bytesPerImage)
        }

        // An allocation failure must leave the command buffer available for the fallback blit.
        guard let buffer = device.makeBuffer(length: sizeMax, options: .storageModePrivate),
              let encoder = commandBuffer.makeBlitCommandEncoder() else { return false }
        defer { encoder.endEncoding() }
        encoder.fill(buffer: buffer, range: 0 ..< sizeMax, value: 0)

        for (texture, layout) in zip(_clearTextures, layouts) {
            encoder.copy(
                from: buffer,
                sourceOffset: 0,
                sourceBytesPerRow: layout.bytesPerRow,
                sourceBytesPerImage: layout.bytesPerImage,
                sourceSize: MTLSize(width: texture.width, height: texture.height, depth: 1),
                to: texture,
                destinationSlice: 0,
                destinationLevel: 0,
                destinationOrigin: .init()
            )
        }
        _clearTextures.removeAll(keepingCapacity: true)
        return true
    }

    private func invalidateShaderFrame() {
        shaderFrameReady = false
        // Discard partial allocation and temporal state before the next attempt.
        _clearTextures.removeAll(keepingCapacity: true)
        for i in 0 ..< passCount {
            pass[i].renderTarget = .init()
            pass[i].feedbackTarget = .init()
        }
        if historyCount > 0 {
            for i in 0 ... historyCount { historyTextures[i] = .init() }
            historyNeedsInit = true
        }
        renderTargetsNeedResize = true
    }

    private func prepareNextFrame(sourceTexture: MTLTexture, commandBuffer: MTLCommandBuffer) {
        shaderFrameReady = false
        fallbackTexture = sourceTexture
        defer { if !shaderFrameReady { invalidateShaderFrame() } }
        if historyCount > 0, historyPixelFormat != sourceTexture.pixelFormat {
            historyPixelFormat = sourceTexture.pixelFormat
            historyNeedsInit = true
            renderTargetsNeedResize = true
        }
        // Validate before converting to Int or submitting any allocation/copy to Metal.
        guard Self.textureDimensions(sourceRect.size, limit: maxTextureDimension2D) != nil,
              sourceRect.origin.x.isFinite, sourceRect.origin.y.isFinite,
              sourceRect.origin.x >= 0, sourceRect.origin.y >= 0,
              sourceRect.maxX <= CGFloat(sourceTexture.width),
              sourceRect.maxY <= CGFloat(sourceTexture.height),
              hasValidViewport, resizeRenderTargets(), updateHistory() else { return }
        guard clearTexturesWithCommandBuffer(commandBuffer) else { return }

        if historyCount == 0 {
            // No need to copy, set the sourceTexture to Original / OriginalHistory0 semantic
            initTexture(&historyTextures[0], withTexture: sourceTexture)
        } else {
            guard let texture = historyTextures[0].view else { return }

            let orig = MTLOrigin(x: Int(sourceRect.origin.x), y: Int(sourceRect.origin.y), z: 0)
            let size = MTLSize(width: Int(sourceRect.width), height: Int(sourceRect.height), depth: 1)
            let zero = MTLOrigin()

            guard let bce = commandBuffer.makeBlitCommandEncoder() else { return }
            bce.copy(
                from: sourceTexture,
                sourceSlice: 0,
                sourceLevel: 0,
                sourceOrigin: orig,
                sourceSize: size,
                to: texture,
                destinationSlice: 0,
                destinationLevel: 0,
                destinationOrigin: zero
            )
            bce.endEncoding()
        }
        frameCount &+= 1
        shaderFrameReady = true
    }

    private func initTexture(_ t: inout Texture, withDescriptor td: MTLTextureDescriptor) -> Bool {
        guard let texture = device.makeTexture(descriptor: td) else { return false }
        initTexture(&t, withTexture: texture)
        return true
    }

    private func initTexture(_ t: inout Texture, withTexture tex: MTLTexture) {
        t.view = tex
        t.size = .init(width: tex.width, height: tex.height)
    }

    private func initHistory() -> Bool {
        guard historyPixelFormat.bytesPerPixel > 0 else { return false }
        let td = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: historyPixelFormat,
            width: Int(sourceRect.width),
            height: Int(sourceRect.height),
            mipmapped: false
        )
        td.storageMode = .private
        td.usage = [.shaderRead]

        for i in 0 ... historyCount {
            guard initTexture(&historyTextures[i], withDescriptor: td),
                  let view = historyTextures[i].view else { return false }
            _clearTextures.append(view)
        }
        historyNeedsInit = false
        return true
    }

    /// Sampling for the final blit and shader passes that leave filtering unspecified.
    public var finalBlitSampling: Sampling = .nearest {
        didSet {
            guard finalBlitSampling != oldValue else { return }
            setDefaultFilteringLinear(finalBlitSampling == .linear)
        }
    }

    /// Compatibility spelling for hosts using a Boolean sharp-pixel preference.
    public var finalBlitLinear: Bool {
        get { finalBlitSampling == .linear }
        set { finalBlitSampling = newValue ? .linear : .nearest }
    }

    private enum SDRArtworkTransfer: UInt32 {
        case unchanged, decodeSRGB, encodeSRGB

        init(source: MTLPixelFormat, target: MTLPixelFormat) {
            switch source {
            case .rgba8Unorm, .bgra8Unorm:
                self = target == .rgba8Unorm_srgb || target == .bgra8Unorm_srgb ? .decodeSRGB : .unchanged
            case .rgba8Unorm_srgb, .bgra8Unorm_srgb, .rgba16Float, .rgba32Float:
                self = target == .rgba8Unorm || target == .bgra8Unorm ? .encodeSRGB : .unchanged
            default:
                self = .unchanged
            }
        }
    }

    private func renderTexture(
        _ texture: MTLTexture,
        renderCommandEncoder rce: MTLRenderCommandEncoder,
        hdrOutput: HDROutput? = nil,
        linear: Bool = false,
        crop: CGRect? = nil,
        artworkTransfer: SDRArtworkTransfer = .unchanged,
        applyVideoGrade: Bool = true,
        viewport: MTLViewport? = nil
    ) {
        var blitUniforms = uniforms
        blitUniforms.artworkTransfer = artworkTransfer.rawValue
        if let crop {
            let full = CGRect(x: 0, y: 0, width: texture.width, height: texture.height)
            if crop != full, crop.width >= 1, crop.height >= 1, full.contains(crop) {
                blitUniforms.sampleRect = SIMD4(Float(crop.minX), Float(crop.minY), Float(crop.width), Float(crop.height))
            }
        }
        if !applyVideoGrade {
            blitUniforms.gamma = 1
            blitUniforms.brightness = 1
        }
        rce.setVertexBytes(&blitUniforms, length: MemoryLayout<Uniforms>.stride, index: BufferIndex.uniforms.rawValue)
        // The final-blit fragments read `uniforms` (brightness/gamma/hdrBoost via
        // applyGrade) — bind it to the FRAGMENT stage too, or they sample an unbound
        // buffer (garbage / black screen). Defaults (1/1/2.5) are behavior-neutral.
        rce.setFragmentBytes(&blitUniforms, length: MemoryLayout<Uniforms>.stride, index: BufferIndex.uniforms.rawValue)
        let hdrPipeline: MTLRenderPipelineState?
        switch hdrOutput {
        case .boosted: hdrPipeline = outputPipelines.hdrBoosted
        case .linear: hdrPipeline = outputPipelines.hdrLinear
        case nil: hdrPipeline = nil
        }
        rce.setRenderPipelineState(hdrPipeline ?? outputPipelines.standard)
        let filter: ShaderPassFilter = linear ? .linear : .nearest
        rce.setFragmentSamplerState(samplers[filter][.edge], index: SamplerIndex.draw.rawValue)
        rce.setViewport(viewport ?? outputFrame.viewport)
        rce.setFragmentTexture(texture, index: TextureIndex.color.rawValue)
        rce.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
    }

    /// Encodes a frame. With requireCompleteFrame, a failed shader pass prevents the fallback blit.
    /// The background fills the drawable with nearest sampling and shares the picture's orientation.
    /// The foreground replaces pixels inside its aperture, preserving the emulator's opaque video contract.
    @discardableResult
    public func render(
        sourceTexture: MTLTexture,
        commandBuffer: MTLCommandBuffer,
        renderPassDescriptor rpd: MTLRenderPassDescriptor,
        flipVertically: Bool = false,
        requireCompleteFrame: Bool = false,
        background: MTLTexture? = nil
    ) -> Bool {
        guard rpd.colorAttachments[0].texture?.pixelFormat == outputColorPixelFormat else { return false }
        let complete = renderOffscreenPasses(sourceTexture: sourceTexture, commandBuffer: commandBuffer)
        if requireCompleteFrame && !complete { return false }
        if let rce = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) {
            if let background, let target = rpd.colorAttachments[0].texture {
                if flipVertically {
                    rce.setVertexBytes(&vertexFlipped, length: vertexSizeBytes, index: BufferIndex.positions.rawValue)
                } else {
                    rce.setVertexBytes(&vertex, length: vertexSizeBytes, index: BufferIndex.positions.rawValue)
                }
                let unormArtwork = background.pixelFormat == .bgra8Unorm || background.pixelFormat == .rgba8Unorm
                let transfer = target.pixelFormat == .rgba16Float && unormArtwork ? artworkHDROutput : nil
                renderTexture(background, renderCommandEncoder: rce, hdrOutput: transfer,
                              artworkTransfer: SDRArtworkTransfer(source: background.pixelFormat, target: target.pixelFormat),
                              applyVideoGrade: false,
                              viewport: MTLViewport(originX: 0, originY: 0, width: Double(target.width),
                                                    height: Double(target.height), znear: 0, zfar: 1))
            }
            if !didLogOnce {
                // Log a compact summary only once per load
                if diagnostics.logOnce {
                    var missingTotals = [Int](repeating: 0, count: passCount)
                    var missingDetail: [String] = []
                    for i in 0 ..< passCount {
                        var present: Set<Int> = []
                        let expected = (i < expectedTextureBindingsPerPass.count) ? expectedTextureBindingsPerPass[i] :
                            []
                        if let texs = pass[i].bindings?.textures {
                            for t in texs {
                                present.insert(Int(t.binding))
                            }
                        }
                        var m = 0
                        var names: [String] = []
                        for (b, n) in expected {
                            if !present.contains(Int(b)) {
                                m += 1; names.append(n)
                            }
                        }
                        missingTotals[i] = m
                        if m > 0 {
                            missingDetail.append("p\(i): \(names.joined(separator: ","))")
                        }
                    }
                    os_log(
                        "[Shaders] First render: drawable=%.0fx%.0f src=%dx%d fmt out=%d src=%d missing=%{public}@ details=%{public}@",
                        log: .default,
                        type: .info,
                        Double(outputFrame.outputSize.x),
                        Double(outputFrame.outputSize.y),
                        sourceTexture.width,
                        sourceTexture.height,
                        outputColorPixelFormat.rawValue,
                        sourceTexture.pixelFormat.rawValue,
                        String(describing: missingTotals),
                        missingDetail.joined(separator: " | ")
                    )
                }
                didLogOnce = true
            }
            let didEncode = renderFinalPass(withCommandEncoder: rce, flipVertically: flipVertically)
            rce.endEncoding()
            if !didEncode { invalidateShaderFrame() }
            return didEncode
        }
        return false
    }

    /// Prepares and encodes the offscreen passes. Rendering the final pass after failure blits the source.
    @discardableResult
    public func renderOffscreenPasses(sourceTexture: MTLTexture, commandBuffer: MTLCommandBuffer) -> Bool {
        guard hasShader, passCount > 0 else {
            fallbackTexture = sourceTexture
            shaderFrameReady = false
            guard hasValidViewport else { return false }
            frameCount &+= 1
            return true
        }
        prepareNextFrame(sourceTexture: sourceTexture, commandBuffer: commandBuffer)
        guard shaderFrameReady else { return false }
        let lastPassIsDirect = pass[lastPassIndex].renderTarget.view == nil
        updateBuffersForPasses(lastPassIsDirect: lastPassIsDirect)

        // swap feedback render targets
        for i in 0 ..< passCount where pass[i].hasFeedback {
            (pass[i].renderTarget, pass[i].feedbackTarget) = (pass[i].feedbackTarget, pass[i].renderTarget)
        }

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].loadAction = .dontCare
        rpd.colorAttachments[0].storeAction = .store
        let count = lastPassIsDirect ? passCount - 1 : passCount
        for i in 0 ..< count {
            rpd.colorAttachments[0].texture = pass[i].renderTarget.view
            guard rpd.colorAttachments[0].texture != nil,
                  let rce = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else {
                invalidateShaderFrame()
                return false
            }
            rce.setVertexBytes(&vertex, length: vertexSizeBytes, index: BufferIndex.positions.rawValue)
            rce.setViewport(pass[i].viewport)
            let didEncode = renderPassIndex(i, renderCommandEncoder: rce)
            rce.endEncoding()
            guard didEncode else {
                invalidateShaderFrame()
                return false
            }
        }
        return true
    }

    // MARK: - Debug helpers

    public var debugPassCount: Int {
        passCount
    }

    public func debugRenderPass(
        index: Int,
        commandBuffer: MTLCommandBuffer,
        renderPassDescriptor rpd: MTLRenderPassDescriptor
    ) -> Bool {
        guard index >= 0, index < passCount else { return false }
        guard shaderFrameReady, hasValidViewport, rpd.colorAttachments[0].texture?.pixelFormat == outputColorPixelFormat,
              let view = pass[index].renderTarget.view else { return false }
        guard let rce = commandBuffer.makeRenderCommandEncoder(descriptor: rpd) else { return false }
        rce.setVertexBytes(&vertex, length: vertexSizeBytes, index: BufferIndex.positions.rawValue)
        renderTexture(view, renderCommandEncoder: rce)
        rce.endEncoding()
        return true
    }

    private func updateBuffersForPasses(lastPassIsDirect: Bool) {
        // The pass that writes to the drawable applies presentation rotation.
        lastPassProjection = lastPassIsDirect ? uniforms.projectionMatrix : uniformsNoRotate.projectionMatrix
        for i in 0 ..< passCount {
            pass[i].frameDirection = Int32(clamping: frameDirection)
            pass[i].frameCount = UInt32(truncatingIfNeeded: frameCount)
            if pass[i].frameCountMod != 0 {
                pass[i].frameCount %= pass[i].frameCountMod
            }

            // Skip a pass whose shader failed to compile (bindings == nil)
            // instead of force-unwrapping and crashing in the render loop.
            guard let bindings = pass[i].bindings else {
                logFilterFailureOnce(
                    "updateBuffersForPasses: pass \(i) has no bindings (shader compile failed); skipping"
                )
                continue
            }

            for j in 0 ..< Constants.maxConstantBuffers {
                let sem = bindings.buffers[j]

                guard
                    sem.bindingVert != nil || sem.bindingFrag != nil,
                    !sem.uniforms.isEmpty
                else { continue }

                if let buffer = pass[i].buffers[j] {
                    let data = buffer.contents()
                    for uniform in sem.uniforms {
                        data.advanced(by: uniform.offset).copyMemory(from: uniform.data, byteCount: uniform.size)
                    }
                    #if os(macOS)
                        if !deviceHasUnifiedMemory {
                            buffer.didModifyRange(0 ..< buffer.length)
                        }
                    #endif
                }
            }
        }
    }

    // these fields are used as temporary storage when rendering each pass
    private var _renderTextures: [MTLTexture?] = .init(repeating: nil, count: Constants.maxShaderBindings)
    private var _renderSamplers: [MTLSamplerState?] = .init(repeating: nil, count: Constants.maxShaderBindings)
    private var _renderbOffsets: [Int] = .init(repeating: 0, count: Constants.maxConstantBuffers)

    private func renderPassIndex(_ i: Int, renderCommandEncoder rce: MTLRenderCommandEncoder) -> Bool {
        defer {
            // clear references from temporary buffers
            for i in 0 ..< Constants.maxShaderBindings {
                _renderTextures[i] = nil
                _renderSamplers[i] = nil
            }
        }

        // A pass whose shader failed to compile has nil bindings/state. Skip it
        // (this pass goes undrawn — downstream passes may sample stale data,
        // visually wrong but not a crash) rather than force-unwrap in the loop.
        guard let bindings = pass[i].bindings, let state = pass[i].state else {
            logFilterFailureOnce("renderPassIndex: pass \(i) missing bindings/state (shader compile failed); skipping")
            return false
        }

        for bind in bindings.textures {
            let binding = Int(bind.binding)
            _renderTextures[binding] = bind.texture.load(as: MTLTexture?.self)
            _renderSamplers[binding] = samplers[bind.filter][bind.wrap]
        }

        // Debug: force previous pass output at binding 0 (for passes > 0)
        if i > 0, diagnostics.forcePreviousOutputAtBindingZero {
            if let prev = pass[i - 1].renderTarget.view {
                _renderTextures[0] = prev
                if _renderSamplers[0] == nil {
                    _renderSamplers[0] = samplers[.nearest][.edge]
                }
            }
        }

        // Debug: targeted mapping of 'source' semantics to expected binding
        if diagnostics.mapSourceSemantics {
            let expected = (i < expectedTextureBindingsPerPass.count) ? expectedTextureBindingsPerPass[i] : []
            var targetBindings: [Int] = []
            for (b, n) in expected {
                let lower = n.lowercased()
                if lower.contains("source") || (i == 0 && lower.contains("original")) {
                    targetBindings.append(b)
                }
            }
            if !targetBindings.isEmpty {
                if i == 0 {
                    if let src = historyTextures[0].view {
                        for b in targetBindings {
                            _renderTextures[b] = src
                            if _renderSamplers[b] == nil {
                                _renderSamplers[b] = samplers[.nearest][.edge]
                            }
                        }
                    }
                } else {
                    if let prev = pass[i - 1].renderTarget.view {
                        for b in targetBindings {
                            _renderTextures[b] = prev
                            if _renderSamplers[b] == nil {
                                _renderSamplers[b] = samplers[.nearest][.edge]
                            }
                        }
                    }
                }
            }
        }

        // Compatibility fallback: ensure binding 0 carries a valid source
        let compatPass0 = diagnostics.useSourceAtUnboundFirstPassBindingZero
        let compatPrev = diagnostics.usePreviousOutputAtUnboundBindingZero
        if _renderTextures[0] == nil {
            if i == 0, compatPass0 {
                if let src = historyTextures[0].view {
                    _renderTextures[0] = src
                }
                if _renderSamplers[0] == nil {
                    _renderSamplers[0] = samplers[.nearest][.edge]
                }
            } else if i > 0, compatPrev {
                if let prev = pass[i - 1].renderTarget.view {
                    _renderTextures[0] = prev
                }
                if _renderSamplers[0] == nil {
                    _renderSamplers[0] = samplers[.nearest][.edge]
                }
            }
        }

        // Only declared samplers require a placeholder if the device cannot allocate one.
        for idx in 0 ..< Constants.maxShaderBindings where _renderTextures[idx] == nil {
            _renderTextures[idx] = checkers
        }
        guard bindings.textures.allSatisfy({ _renderTextures[$0.binding] != nil }) else { return false }

        // Debug: force binding 0 to checkerboard for pass 0 to validate sampling
        if i == 0, diagnostics.forceFirstBindingChecker, let checkers {
            _renderTextures[0] = checkers
            os_log("pass %d: forced binding 0 to checkerboard", log: .default, type: .debug, i)
        }

        // Debug: force all textures to checker and patch size uniforms
        if diagnostics.forceAllCheckers, let checkers {
            for idx in 0 ..< Constants.maxShaderBindings {
                _renderTextures[idx] = checkers
            }
            let w = Float(checkers.width)
            let h = Float(checkers.height)
            let sizeVec: [Float] = [w, h, 1.0 / max(1, w), 1.0 / max(1, h)]
            for j in 0 ..< Constants.maxConstantBuffers {
                guard let buf = pass[i].buffers[j] else { continue }
                let dest = buf.contents()
                for uni in bindings.buffers[j].uniforms {
                    if uni.size == MemoryLayout<Float>.stride * 4, uni.name.lowercased().contains("size") {
                        sizeVec.withUnsafeBytes { src in
                            dest.advanced(by: uni.offset).copyMemory(from: src.baseAddress!, byteCount: uni.size)
                        }
                    }
                }
            }
            os_log("pass %d: forced all bindings to checker and patched size uniforms", log: .default, type: .debug, i)
        }

        // enqueue commands
        rce.setRenderPipelineState(state)
        rce.label = state.label

        rce.setVertexBuffers(pass[i].vBuffers, offsets: _renderbOffsets, range: 0 ..< Constants.maxConstantBuffers)
        rce.setFragmentBuffers(pass[i].fBuffers, offsets: _renderbOffsets, range: 0 ..< Constants.maxConstantBuffers)
        rce.setFragmentTextures(_renderTextures, range: 0 ..< Constants.maxShaderBindings)
        rce.setFragmentSamplerStates(_renderSamplers, range: 0 ..< Constants.maxShaderBindings)
        rce.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        return true
    }

    /// Encodes the last shader pass or blits the frame prepared by renderOffscreenPasses.
    @discardableResult
    public func renderFinalPass(withCommandEncoder rce: MTLRenderCommandEncoder, flipVertically: Bool) -> Bool {
        guard hasValidViewport else { return false }
        rce.setViewport(outputFrame.viewport)
        if flipVertically {
            rce.setVertexBytes(&vertexFlipped, length: vertexSizeBytes, index: BufferIndex.positions.rawValue)
        } else {
            rce.setVertexBytes(&vertex, length: vertexSizeBytes, index: BufferIndex.positions.rawValue)
        }

        let needHDR = outputColorPixelFormat == .rgba16Float
        if !shaderFrameReady || !hasShader || passCount == 0 {
            guard let texture = fallbackTexture else { return false }
            renderTexture(texture, renderCommandEncoder: rce, hdrOutput: needHDR ? sourceHDROutput : nil,
                          linear: finalBlitLinear, crop: sourceRect)
        } else if let view = pass[lastPassIndex].renderTarget.view {
            renderTexture(view, renderCommandEncoder: rce, hdrOutput: needHDR ? shaderHDROutput : nil, linear: finalBlitLinear)
        } else {
            return renderPassIndex(lastPassIndex, renderCommandEncoder: rce)
        }
        return true
    }

    private var hasValidViewport: Bool {
        let viewport = outputFrame.viewport
        return viewport.originX.isFinite && viewport.originY.isFinite &&
            Self.textureDimensions(CGSize(width: viewport.width, height: viewport.height), limit: maxTextureDimension2D) != nil
    }

    // Metal's published 2D texture limits for the device's supported GPU family.
    // https://developer.apple.com/metal/capabilities/
    private static func textureLimit(for device: MTLDevice) -> Int {
        if #available(iOS 26, tvOS 26, macOS 26, visionOS 26, *),
           device.supportsFamily(.apple10) { return 32768 }
        return device.supportsFamily(.apple3) || device.supportsFamily(.mac2) ? 16384 : 8192
    }

    static func textureDimensions(_ size: CGSize, limit: Int) -> (width: Int, height: Int)? {
        guard size.width.isFinite, size.height.isFinite,
              size.width >= 1, size.height >= 1,
              size.width <= CGFloat(limit), size.height <= CGFloat(limit) else { return nil }
        return (Int(size.width), Int(size.height))
    }

    // MARK: - Render target memory budget

    /// One pass's render target, as the preset asks for it.
    struct RenderTargetRequest: Equatable {
        var size: CGSize
        var bytesPerPixel: Int
        /// 0 when the pass draws straight into the output, 2 when it also keeps a feedback copy.
        var copies: Int
        /// False for the last pass (the output's own size) and for a pass the preset sizes in pixels.
        var canShrink: Bool

        func bytes(at size: CGSize) -> Double {
            Double(copies) * Double(bytesPerPixel) * Double(size.width) * Double(size.height)
        }
    }

    /// The most memory one chain's render targets and history may take. Starts at
    /// `renderTargetBudget(physicalMemory:)` for this device.
    var renderTargetBudget = FilterChain.renderTargetBudget(physicalMemory: ProcessInfo.processInfo.physicalMemory) {
        didSet {
            guard renderTargetBudget != oldValue else { return }
            renderTargetsNeedResize = true
            didLogBudgetShrink = false
        }
    }

    private var didLogBudgetShrink = false

    /// An eighth of the device's memory, between 256 MB and 2 GB: about 700 MB on a 6 GB iPad.
    static func renderTargetBudget(physicalMemory: UInt64) -> Int {
        let mib: UInt64 = 1_048_576
        return Int(min(max(physicalMemory / 8, 256 * mib), 2048 * mib))
    }

    /// The sizes to allocate so the chain stays inside `budget` bytes, or `nil` when it cannot.
    ///
    /// Presets size their passes as multiples of the source, cumulatively, and they were written
    /// for 240-line pictures. Given a display-sized picture, a "4x" pass asks for a target four
    /// times the display, and nothing bounded the chain's total: in iCube one bundled preset's
    /// targets came to 3.8 GB on an iPad Pro and iOS killed the app for memory (2026-11-25). Every
    /// dimension was inside Metal's limit, so a per-texture check does not catch it.
    ///
    /// Over budget, the targets that may shrink are scaled by one common factor, which keeps the
    /// ratio between consecutive passes. `fixedBytes` (the history copies) and targets that may not
    /// shrink are counted but left alone.
    static func fitRenderTargets(_ requests: [RenderTargetRequest], fixedBytes: Double, budget: Double) -> [CGSize]? {
        var fixed = fixedBytes
        var shrinkable = 0.0
        for request in requests {
            if request.canShrink {
                shrinkable += request.bytes(at: request.size)
            } else {
                fixed += request.bytes(at: request.size)
            }
        }
        guard fixed.isFinite, shrinkable.isFinite, budget.isFinite else { return nil }
        if fixed + shrinkable <= budget { return requests.map(\.size) }
        guard fixed < budget, shrinkable > 0 else { return nil }
        let available = budget - fixed
        func sizes(at factor: Double) -> [CGSize] {
            requests.map { request in
                guard request.canShrink else { return request.size }
                return CGSize(
                    width: max(1, (request.size.width * factor).rounded(.down)),
                    height: max(1, (request.size.height * factor).rounded(.down))
                )
            }
        }
        // Bytes go with the square of the linear factor, and rounding down keeps the total under
        // budget, except where a dimension is held at one pixel. Then the others shrink further.
        var factor = (available / shrinkable).squareRoot()
        for _ in 0 ..< 64 {
            let fitted = sizes(at: factor)
            let total = zip(requests, fitted).reduce(0.0) { $0 + ($1.0.canShrink ? $1.0.bytes(at: $1.1) : 0) }
            if total <= available { return fitted }
            let canShrinkFurther = zip(requests, fitted).contains { $0.canShrink && ($1.width > 1 || $1.height > 1) }
            guard canShrinkFurther else { return nil }
            factor *= available / total
        }
        return nil
    }

    /// The chain's render target sizes as the loaded preset asks for them, or `nil` when one is not
    /// a usable size.
    private func renderTargetRequests(viewportSize: CGSize) -> [RenderTargetRequest]? {
        var sourceSize = sourceRect.size
        var requests: [RenderTargetRequest] = []
        for i in 0 ..< passCount {
            let p = pass[i]
            let size = p.isScaled ? p.getOutputSize(viewport: viewportSize, source: sourceSize)
                : (i == lastPassIndex ? viewportSize : sourceSize)
            guard size.width.isFinite, size.height.isFinite, size.width >= 1, size.height >= 1 else { return nil }
            let isLast = i == lastPassIndex
            let drawsToOutput = isLast && isDirectOutput(pass: p, size: size, viewportSize: viewportSize)
            requests.append(RenderTargetRequest(
                size: size,
                bytesPerPixel: p.format.bytesPerPixel,
                copies: drawsToOutput ? 0 : (p.hasFeedback ? 2 : 1),
                canShrink: !isLast && !p.hasAbsoluteSize
            ))
            sourceSize = size
        }
        return requests
    }

    private func isDirectOutput(pass: Pass, size: CGSize, viewportSize: CGSize) -> Bool {
        size == viewportSize && pass.format == outputColorPixelFormat && !pass.hasFeedback && !requiresFinalBlit
    }

    /// History retains one surface per frame at the source format.
    private var historyBytes: Double {
        guard historyCount > 0 else { return 0 }
        return Double(historyCount + 1) * Double(sourceRect.width) * Double(sourceRect.height) * Double(historyPixelFormat.bytesPerPixel)
    }

    private func logBudgetShrink(from requested: CGSize, to size: CGSize) {
        guard !didLogBudgetShrink else { return }
        didLogBudgetShrink = true
        os_log(
            "[Shaders] render targets shrunk to fit %d MB (a pass asked for %.0f x %.0f, gets %.0f x %.0f)",
            log: .default, type: .info, renderTargetBudget / 1_048_576,
            Double(requested.width), Double(requested.height), Double(size.width), Double(size.height)
        )
    }

    private func resizeRenderTargets() -> Bool {
        guard renderTargetsNeedResize else { return true }

        let viewportSize = CGSize(width: outputFrame.viewport.width, height: outputFrame.viewport.height)
        // Preflight the entire chain before modifying targets or asking Metal to allocate.
        guard let requests = renderTargetRequests(viewportSize: viewportSize),
              let sizes = Self.fitRenderTargets(requests, fixedBytes: historyBytes, budget: Double(renderTargetBudget))
        else { return false }
        for (request, size) in zip(requests, sizes) {
            guard Self.textureDimensions(size, limit: maxTextureDimension2D) != nil else { return false }
            if size != request.size { logBudgetShrink(from: request.size, to: size) }
        }

        for i in 0 ..< passCount {
            let pass = pass[i]
            let passSize = sizes[i]

            // Ensure per-pass viewport matches the render target size
            self.pass[i].viewport = MTLViewport(
                originX: 0,
                originY: 0,
                width: passSize.width,
                height: passSize.height,
                znear: 0,
                zfar: 1
            )

            // os_log("pass %d, render target size %0.0f x %0.0f", log: .default, type: .debug, i, passSize.width, passSize.height)

            let fmt = self.pass[i].format
            if let tex = self.pass[i].renderTarget.view,
               tex.width == Int(passSize.width),
               tex.height == Int(passSize.height),
               !(i == lastPassIndex && isDirectOutput(pass: pass, size: passSize, viewportSize: viewportSize)),
               !self.pass[i].hasFeedback ||
               (self.pass[i].feedbackTarget.view?.width == tex.width &&
                   self.pass[i].feedbackTarget.view?.height == tex.height) {
                os_log(
                    "pass %d: 🏎️🔥 skip resize, tex (w: %d, h: %d) == pass (w: %d, h: %d)",
                    log: .default,
                    type: .debug,
                    i,
                    tex.width,
                    tex.height,
                    Int(passSize.width),
                    Int(passSize.height)
                )
                let size = TextureSize(width: Int(passSize.width), height: Int(passSize.height))
                self.pass[i].renderTarget.size = size
                if self.pass[i].hasFeedback {
                    self.pass[i].feedbackTarget.size = size
                }
                continue
            }

            let width = Int(passSize.width)
            let height = Int(passSize.height)
            // If last pass fully matches the output viewport and the output pixel format, render directly to final target
            if i == lastPassIndex, isDirectOutput(pass: pass, size: passSize, viewportSize: viewportSize) {
                self.pass[i].renderTarget.size = .init(width: width, height: height)
                self.pass[i].renderTarget.view = nil
            } else {
                let td = MTLTextureDescriptor.texture2DDescriptor(
                    pixelFormat: fmt,
                    width: width,
                    height: height,
                    mipmapped: false
                )
                td.storageMode = .private
                td.usage = [.shaderRead, .renderTarget]
                td.resourceOptions = .storageModePrivate
                td.allowGPUOptimizedContents = true
                guard initTexture(&self.pass[i].renderTarget, withDescriptor: td) else { return false }
                // textures should be cleared before first use
                if let view = self.pass[i].renderTarget.view { _clearTextures.append(view) }

                let label = String(format: "Pass %02d Output", i)
                self.pass[i].renderTarget.view?.label = label
                if self.pass[i].hasFeedback {
                    guard initTexture(&self.pass[i].feedbackTarget, withDescriptor: td) else { return false }
                    self.pass[i].feedbackTarget.view?.label = label
                    if let fb = self.pass[i].feedbackTarget.view { _clearTextures.append(fb) }
                }
            }
        }

        renderTargetsNeedResize = false
        return true
    }

    private func freeShaderResources() {
        pass = .init(repeating: .init(), count: Constants.maxShaderPasses)
        luts = .init(repeating: .init(), count: Constants.maxTextures)
        historyTextures = .init(repeating: .init(), count: Constants.maxFrameHistory + 1)

        parameters = .init(repeating: 0, count: Constants.maxParameters)
        parametersMap = [:]
        parametersCount = 0

        historyCount = 0
        historyPixelFormat = .invalid
        _clearTextures.removeAll(keepingCapacity: true)
        expectedTextureBindingsPerPass.removeAll(keepingCapacity: true)
        passCount = 0
        lastPassIndex = 0
        hasShader = false
        shaderFrameReady = false
        fallbackTexture = nil
    }

    /// Loads a preset. Strict LUT loading fails the preset if any artwork or lookup texture is unavailable.
    /// Injected LUTs must come from this chain’s Metal device and support shader reads.
    public func setCompiledShader(_ container: CompiledShaderContainer, requireLUTs: Bool = false, textures: [String: MTLTexture] = [:]) throws {
        let signpostID = OSSignpostID(log: Self.signpostLog)
        os_signpost(.begin, log: Self.signpostLog, name: "ShaderCompile", signpostID: signpostID)
        defer { os_signpost(.end, log: Self.signpostLog, name: "ShaderCompile", signpostID: signpostID) }
        freeShaderResources()
        defer { if !hasShader { freeShaderResources() } }

        _ = CACurrentMediaTime()

        let ss = container.shader

        // A malformed/oversized preset must fail GRACEFULLY, not trap. The callers
        // (DOLShaderPostProcessor) wrap setCompiledShader in do/catch and render
        // blank on a throw — but an out-of-bounds index or a duplicate-key
        // Dictionary init is an uncatchable Swift trap (EXC_BREAKPOINT) that
        // crashed the whole app while scrolling the filter preview. Guard the
        // fixed-capacity limits up front and throw instead.
        guard ss.passes.count > 0, ss.passes.count <= Constants.maxShaderPasses else {
            logFilterFailureOnce(
                "setCompiledShader: pass count \(ss.passes.count) out of range (1...\(Constants.maxShaderPasses)); skipping shader"
            )
            throw InitError.invalidShader
        }
        guard ss.luts.count <= Constants.maxTextures else {
            logFilterFailureOnce(
                "setCompiledShader: lut count \(ss.luts.count) exceeds \(Constants.maxTextures); skipping shader"
            )
            throw InitError.invalidShader
        }
        guard ss.parameters.count <= Constants.maxParameters else {
            logFilterFailureOnce(
                "setCompiledShader: parameter count \(ss.parameters.count) exceeds \(Constants.maxParameters); skipping shader"
            )
            throw InitError.invalidShader
        }

        passCount = ss.passes.count
        lastPassIndex = passCount - 1

        parametersCount = ss.parameters.count
        // Keep-first uniquing — `uniqueKeysWithValues:` fatalError-traps on a
        // duplicate parameter name (common in hand-authored / multi-pass presets),
        // which is the strongest candidate for the scroll-far-and-crash report.
        parametersMap = .init(
            ss.parameters.enumerated().map { index, param in (param.name, index) },
            uniquingKeysWith: { first, _ in first }
        )
        parameters = .init(ss.parameters.map { ($0.initial as NSDecimalNumber).floatValue })

        let texStride = MemoryLayout<Texture>.stride
        let texViewOffset = MemoryLayout<Texture>.offset(of: \.view)!
        let texSizeOffset = MemoryLayout<Texture>.offset(of: \.size)!

        // Determine required frame history from usage to avoid under-allocation by containers missing historyCount
        // metadata
        var requiredHistory = 0
        for pass in ss.passes {
            for t in pass.textures where t.semantic == .originalHistory {
                guard (0 ..< Constants.maxFrameHistory).contains(t.index) else { throw InitError.invalidShader }
                requiredHistory = max(requiredHistory, t.index + 1)
            }
        }

        guard (0 ... Constants.maxFrameHistory).contains(ss.historyCount) else { throw InitError.invalidShader }

        // Prepare expected texture bindings map for diagnostics
        expectedTextureBindingsPerPass = Array(repeating: [], count: passCount)

        for passNumber in 0 ..< passCount {
            let sem = ShaderPassSemantics()

            withUnsafePointer(to: &historyTextures[0]) {
                let p = UnsafeRawPointer($0)
                sem.addTexture(
                    p.advanced(by: texViewOffset),
                    size: p.advanced(by: texSizeOffset),
                    semantic: .original
                )

                sem.addTexture(
                    p.advanced(by: texViewOffset),
                    stride: texStride,
                    size: p.advanced(by: texSizeOffset),
                    stride: texStride,
                    semantic: .originalHistory
                )

                if passNumber == 0 {
                    // The source texture for first pass is the original input texture
                    sem.addTexture(
                        p.advanced(by: texViewOffset),
                        size: p.advanced(by: texSizeOffset),
                        semantic: .source
                    )
                }
            }

            if passNumber > 0 {
                // The source texture for passes 1..<n is the output of the previous pass
                withUnsafePointer(to: &pass[passNumber - 1].renderTarget) {
                    let p = UnsafeRawPointer($0)
                    sem.addTexture(
                        p.advanced(by: texViewOffset),
                        size: p.advanced(by: texSizeOffset),
                        semantic: .source
                    )
                }
            }

            withUnsafePointer(to: &pass[0]) {
                let p = UnsafeRawPointer($0)

                let rt = p.advanced(by: MemoryLayout<Pass>.offset(of: \.renderTarget)!)
                sem.addTexture(
                    rt.advanced(by: texViewOffset),
                    stride: MemoryLayout<Pass>.stride,
                    size: rt.advanced(by: texSizeOffset),
                    stride: MemoryLayout<Pass>.stride,
                    semantic: .passOutput
                )

                let ft = p.advanced(by: MemoryLayout<Pass>.offset(of: \.feedbackTarget)!)
                sem.addTexture(
                    ft.advanced(by: texViewOffset),
                    stride: MemoryLayout<Pass>.stride,
                    size: ft.advanced(by: texSizeOffset),
                    stride: MemoryLayout<Pass>.stride,
                    semantic: .passFeedback
                )
            }

            withUnsafePointer(to: &luts[0]) {
                let p = UnsafeRawPointer($0)
                sem.addTexture(
                    p.advanced(by: texViewOffset),
                    stride: texStride,
                    size: p.advanced(by: texSizeOffset),
                    stride: texStride,
                    semantic: .user
                )
            }

            if passNumber == lastPassIndex {
                withUnsafePointer(to: &lastPassProjection) {
                    sem.addUniformData(UnsafeRawPointer($0), semantic: .mvp)
                }
            } else {
                withUnsafePointer(to: &uniformsNoRotate.projectionMatrix) {
                    sem.addUniformData(UnsafeRawPointer($0), semantic: .mvp)
                }
            }

            withUnsafePointer(to: &pass[passNumber]) {
                let p = UnsafeRawPointer($0)
                sem.addUniformData(
                    p.advanced(by: MemoryLayout<Pass>.offset(of: \.renderTarget.size)!),
                    semantic: .outputSize
                )
                sem.addUniformData(p.advanced(by: MemoryLayout<Pass>.offset(of: \.frameCount)!), semantic: .frameCount)
                sem.addUniformData(
                    p.advanced(by: MemoryLayout<Pass>.offset(of: \.frameDirection)!),
                    semantic: .frameDirection
                )
            }

            withUnsafePointer(to: &outputFrame.outputSize) {
                sem.addUniformData(UnsafeRawPointer($0), semantic: .finalViewportSize)
            }

            for i in 0 ..< parametersCount {
                withUnsafePointer(to: &parameters[i]) {
                    sem.addUniformData(UnsafeRawPointer($0), forParameterAt: i)
                }
            }

            let bindings = ShaderPassBindings()
            let pass = ss.passes[passNumber]
            // Capture expected bindings for diagnostics (binding index and semantic name)
            self.expectedTextureBindingsPerPass[passNumber] = pass.textures.map { (Int($0.binding), $0.name) }
            try updateBindings(
                passBindings: bindings,
                forPassNumber: passNumber,
                passSemantics: sem,
                pass: pass
            )
            self.pass[passNumber].bindings = bindings
            // The Metal pass pipeline and its target share this format for the lifetime of the preset.
            // Loading in HDR preserves values above 1.0. A live drawable change uses the final blit
            // when the new attachment and the compiled pass format differ.
            if diagnostics.forceBGRA8 {
                self.pass[passNumber].format = .bgra8Unorm
            } else if outputColorPixelFormat == .rgba16Float {
                self.pass[passNumber].format = .rgba16Float
            } else {
                self.pass[passNumber].format = .init(pass.format)
            }
            guard let frameCountMod = UInt32(exactly: pass.frameCountMod) else { throw InitError.invalidShader }
            self.pass[passNumber].frameCountMod = frameCountMod

            // update scaling
            self.pass[passNumber].scaleX = .init(pass.scaleX)
            self.pass[passNumber].scaleY = .init(pass.scaleY)

            let vd = MTLVertexDescriptor()
            if let attr = vd.attributes[VertexAttribute.position.rawValue] {
                attr.offset = MemoryLayout<Vertex>.offset(of: \.position)!
                attr.format = .float4
                attr.bufferIndex = BufferIndex.positions.rawValue
            }
            if let attr = vd.attributes[VertexAttribute.texCoord.rawValue] {
                attr.offset = MemoryLayout<Vertex>.offset(of: \.texCoord)!
                attr.format = .float2
                attr.bufferIndex = BufferIndex.positions.rawValue
            }
            if let l = vd.layouts[BufferIndex.positions.rawValue] {
                l.stride = MemoryLayout<Vertex>.stride
            }

            let psd = MTLRenderPipelineDescriptor()
            if let alias = pass.alias {
                psd.label = "pass \(passNumber) (\(alias))"
            } else {
                psd.label = "pass \(passNumber)"
            }

            if let ca = psd.colorAttachments[0] {
                ca.pixelFormat = self.pass[passNumber].format
                ca.isBlendingEnabled = false
                ca.sourceAlphaBlendFactor = .sourceAlpha
                ca.sourceRGBBlendFactor = .sourceAlpha
                ca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
                ca.destinationRGBBlendFactor = .oneMinusSourceAlpha
            }

            // psd.sampleCount = 1
            psd.vertexDescriptor = vd

            let options = MTLCompileOptions()
            options.languageVersion = try MTLLanguageVersion(ss.languageVersion)
            // makeLibrary(source:) THROWS on a shader that fails to compile
            // (bad MSL, unsupported feature) — caught by the caller's do/catch.
            // makeFunction returns an OPTIONAL; if the compiled entry point isn't
            // named "main0", guard rather than feed nil into the descriptor.
            // Hand-written presets (Provenance's native-metal set) name their
            // vertex entry `vertex_main`; slang presets use `main0` for both stages.
            guard let vertexFunction = try MSLSource.makeFunction(
                device: device, source: pass.vertexSource, options: options, names: ["main0", "vertex_main"]
            ) else {
                logFilterFailureOnce(
                    "setCompiledShader: pass \(passNumber) vertex entry point not found; skipping shader"
                )
                throw InitError.invalidShader
            }
            psd.vertexFunction = vertexFunction

            guard let fragmentFunction = try MSLSource.makeFunction(
                device: device, source: pass.fragmentSource, options: options, names: ["main0", "fragment_main"]
            ) else {
                logFilterFailureOnce(
                    "setCompiledShader: pass \(passNumber) fragment entry point not found; skipping shader"
                )
                throw InitError.invalidShader
            }
            psd.fragmentFunction = fragmentFunction

            self.pass[passNumber].state = try device.makeRenderPipelineState(descriptor: psd)

            guard let passBindings = self.pass[passNumber].bindings else {
                logFilterFailureOnce("setCompiledShader: pass \(passNumber) has no bindings; skipping buffer setup")
                continue
            }
            for j in 0 ..< Constants.maxConstantBuffers {
                let sem = passBindings.buffers[j]

                let size = sem.size
                guard size > 0 else { continue }
                #if os(macOS)
                    let opts: MTLResourceOptions = deviceHasUnifiedMemory ? .storageModeShared : .storageModeManaged
                #else
                    let opts: MTLResourceOptions = .storageModeShared
                #endif
                guard size <= device.maxBufferLength,
                      let buf = device.makeBuffer(length: size, options: opts) else { throw InitError.allocationFailed }
                self.pass[passNumber].buffers[j] = buf

                if let binding = sem.bindingVert {
                    self.pass[passNumber].vBuffers[binding] = buf
                }
                if let binding = sem.bindingFrag {
                    self.pass[passNumber].fBuffers[binding] = buf
                }
            }
        }

        // finalise remaining state
        historyCount = max(ss.historyCount, requiredHistory)
        for pass in ss.passes {
            // A malformed preset can carry a pass.index outside 0..<passCount;
            // indexing self.pass with it is an out-of-bounds trap the caller's
            // do/catch can't intercept. Skip the stray entry instead.
            guard pass.index >= 0, pass.index < passCount else {
                logFilterFailureOnce(
                    "setCompiledShader: pass.index \(pass.index) out of range 0..<\(passCount) for feedback flag; ignoring"
                )
                continue
            }
            self.pass[pass.index].hasFeedback = pass.isFeedback
        }

//        let end = CACurrentMediaTime() - start
//        os_log("Shader load completed in %{xcode:interval}f seconds", log: .default, type: .debug, end)

        try loadLuts(container, strict: requireLUTs, textures: textures)
        hasShader = true
        renderTargetsNeedResize = true
        historyNeedsInit = true

        if !didLogOnce {
            if diagnostics.logOnce {
                let lutsCount = container.shader.luts.count
                os_log(
                    "[Shaders] Loaded: passes=%d history=%d luts=%d",
                    log: .default,
                    type: .info,
                    passCount,
                    historyCount,
                    lutsCount
                )
            }
        }
    }

    private func loadLuts(_ cc: CompiledShaderContainer, strict: Bool, textures: [String: MTLTexture]) throws {
        let opts: [MTKTextureLoader.Option: Any] = [
            .generateMipmaps: false,
            .allocateMipmaps: false,
            .SRGB: false,
            .textureStorageMode: MTLStorageMode.private.rawValue,
        ]

        for (index, lut) in cc.shader.luts.enumerated() {
            if let texture = textures[lut.name] {
                let usage = texture.usage
                guard texture.device === device, usage == .unknown || usage.contains(.shaderRead) else {
                    throw InitError.invalidLUT(lut.name)
                }
                initTexture(&luts[index], withTexture: texture)
                continue
            }
            do {
                let data = try cc.getLUTByName(lut.name)
                guard let cgImg = CGContext.makeForTexture(data: data)?.makeImage() else {
                    throw InitError.invalidLUT(lut.name)
                }
                let texture = try loader.newTexture(cgImage: cgImg, options: opts)
                initTexture(&luts[index], withTexture: texture)
            } catch {
                if strict { throw error }
                os_log(
                    "Unable to load LUT texture, using default. Path '%{public}@: %{public}@",
                    log: .default,
                    type: .error,
                    lut.url.absoluteString,
                    error.localizedDescription
                )
                guard let checkers else { throw InitError.allocationFailed }
                initTexture(&luts[index], withTexture: checkers)
            }
        }
    }

    func updateBindings(
        passBindings: ShaderPassBindings,
        forPassNumber passNumber: Int,
        passSemantics: ShaderPassSemantics,
        pass: Compiled.ShaderPass
    ) throws {
        /// NOTE: every lookup below used to `fatalError`/force-unwrap on a
        /// malformed preset (a uniform referencing a missing parameter index, a
        /// semantic with no registered source, a texture semantic that was never
        /// added). Those are UNCATCHABLE Swift traps — the do/catch around
        /// setCompiledShader can't intercept them, so a single bad shader crashed
        /// the whole app while building its preview in the shader grid. Convert to
        /// a thrown `invalidShader` so the caller skips the shader gracefully.
        func addUniforms(bufferIndex: Int) throws {
            // pass.buffers is a variable-length decoded array (not guaranteed to
            // hold both UBO + Push). An out-of-bounds ARRAY SUBSCRIPT is a fatal
            // trap that `throws` cannot intercept, so guard the count the same way
            // we skip an empty buffer below. A short/malformed preset simply has
            // no descriptor for this slot — skip it.
            guard bufferIndex < pass.buffers.count else { return }
            let desc = pass.buffers[bufferIndex]
            guard desc.size > 0 else { return }
            guard desc.size <= device.maxBufferLength - 15,
                  (desc.bindingVert.map { (0 ..< Constants.maxConstantBuffers).contains($0) } ?? true),
                  (desc.bindingFrag.map { (0 ..< Constants.maxConstantBuffers).contains($0) } ?? true) else {
                throw InitError.invalidShader
            }

            let bind = passBindings.buffers[bufferIndex]
            bind.bindingVert = desc.bindingVert
            bind.bindingFrag = desc.bindingFrag
            bind.size = (desc.size + 0xF) & ~0xF // round up to nearest 16 bytes

            for u in desc.uniforms {
                guard u.offset >= 0, u.size > 0, u.offset <= desc.size, u.size <= desc.size - u.offset else {
                    throw InitError.invalidShader
                }
                switch u.semantic {
                case .floatParameter:
                    guard u.size <= MemoryLayout<Float>.size, let index = u.index,
                          let param = passSemantics.parameter(at: index) else {
                        logFilterFailureOnce(
                            "updateBindings: pass \(passNumber) references missing float parameter (index=\(String(describing: u.index)), name=\(u.name)); skipping shader"
                        )
                        throw InitError.invalidShader
                    }
                    bind.addUniformData(
                        param.data,
                        size: u.size,
                        offset: u.offset,
                        name: u.name
                    )

                case .mvp, .outputSize, .finalViewportSize, .frameCount, .frameDirection:
                    let maximumSize: Int = switch u.semantic {
                    case .mvp: MemoryLayout<simd_float4x4>.size
                    case .frameCount, .frameDirection: MemoryLayout<UInt32>.size
                    default: MemoryLayout<TextureSize>.size
                    }
                    guard u.size <= maximumSize, let sem = passSemantics.uniforms[u.semantic] else {
                        logFilterFailureOnce(
                            "updateBindings: pass \(passNumber) missing uniform semantic \(u.semantic) (name=\(u.name)); skipping shader"
                        )
                        throw InitError.invalidShader
                    }
                    bind.addUniformData(
                        sem.data,
                        size: u.size,
                        offset: u.offset,
                        name: u.name
                    )

                case .originalSize, .sourceSize, .originalHistorySize, .passOutputSize, .passFeedbackSize, .userSize:
                    // Unindexed semantics (SourceSize, OriginalSize) carry no index:
                    // hand-written presets omit it, so treat nil as slot 0.
                    let index = u.index ?? 0
                    guard u.size <= MemoryLayout<TextureSize>.size,
                          let tex = passSemantics.textureUniforms[u.semantic],
                          tex.stride == 0 || (0 ..< textureSlotCount(for: u.semantic)).contains(index) else {
                        logFilterFailureOnce(
                            "updateBindings: pass \(passNumber) missing texture-size semantic \(u.semantic) (index=\(String(describing: u.index)), name=\(u.name)); skipping shader"
                        )
                        throw InitError.invalidShader
                    }
                    bind.addUniformData(
                        tex.size.advanced(by: index * tex.stride),
                        size: u.size,
                        offset: u.offset,
                        name: u.name
                    )
                }
            }
        }

        // UBO
        try addUniforms(bufferIndex: 0)
        // Push
        try addUniforms(bufferIndex: 1)

        for t in pass.textures {
            guard (0 ..< Constants.maxShaderBindings).contains(t.binding),
                  let tex = passSemantics.textures[t.semantic],
                  tex.stride == 0 || (0 ..< textureSlotCount(for: t.semantic)).contains(t.index) else {
                logFilterFailureOnce(
                    "updateBindings: pass \(passNumber) references unregistered texture semantic \(t.semantic) (binding=\(t.binding), name=\(t.name)); skipping shader"
                )
                throw InitError.invalidShader
            }
            let bind = passBindings.addTexture(
                tex.texture.advanced(by: t.index * tex.stride),
                binding: t.binding,
                name: t.name
            )
            bind.wrap = .init(t.wrap)
            bind.filter = .init(t.filter)
        }
    }

    private func textureSlotCount(for semantic: Compiled.ShaderTextureSemantic) -> Int {
        switch semantic {
        case .original, .source: 1
        case .originalHistory: Constants.maxFrameHistory + 1
        case .passOutput, .passFeedback: passCount
        case .user: Constants.maxTextures
        }
    }

    private func textureSlotCount(for semantic: Compiled.ShaderBufferSemantic) -> Int {
        switch semantic {
        case .originalHistorySize: textureSlotCount(for: Compiled.ShaderTextureSemantic.originalHistory)
        case .passOutputSize: textureSlotCount(for: Compiled.ShaderTextureSemantic.passOutput)
        case .passFeedbackSize: textureSlotCount(for: Compiled.ShaderTextureSemantic.passFeedback)
        case .userSize: textureSlotCount(for: Compiled.ShaderTextureSemantic.user)
        default: 1
        }
    }

    public func setValue(_ value: CGFloat, forParameterName name: String) {
        if let index = parametersMap[name] {
            parameters[index] = Float(value)
        }
    }

    public func setValue(_ value: CGFloat, forParameterIndex index: Int) {
        if case 0 ..< parametersCount = index {
            parameters[index] = Float(value)
        }
    }

    public func getValue(forParameterIndex index: Int) -> CGFloat {
        if case 0 ..< parametersCount = index {
            return CGFloat(parameters[index])
        }
        return 0
    }

    typealias SamplerWrapArray<Element> = [Element]
    typealias SamplerFilterArray<Element> = [SamplerWrapArray<Element>]
}

extension FilterChain.SamplerWrapArray {
    subscript(x: ShaderPassWrap) -> Element {
        get { self[x.rawValue] }
        set { self[x.rawValue] = newValue }
    }
}

extension FilterChain.SamplerFilterArray {
    subscript(x: ShaderPassFilter) -> Element {
        get { self[x.rawValue] }
        set { self[x.rawValue] = newValue }
    }
}

// MARK: - Types shared between Metal shaders and Swift

extension FilterChain {
    enum BufferIndex: Int {
        case uniforms = 1
        case positions = 4
    }

    enum VertexAttribute: Int {
        case position = 0
        case texCoord = 1
    }

    enum TextureIndex: Int {
        case color = 0
    }

    enum SamplerIndex: Int {
        case draw = 0
    }

    @frozen @usableFromInline struct Vertex {
        let position: simd_float4
        let texCoord: simd_float2
    }

    @frozen @usableFromInline struct Uniforms {
        /// Field order MUST match the Metal `Uniforms` struct in Shaders.metal
        /// (trailing floats, same order) or the buffer upload misaligns.
        static let empty: Uniforms = .init(
            projectionMatrix: simd_float4x4(),
            outputSize: simd_float2(),
            time: 0,
            brightness: 1,
            gamma: 1,
            hdrBoost: 2.5
        )

        var projectionMatrix: simd_float4x4
        var outputSize: simd_float2
        var time: simd_float1
        var brightness: simd_float1
        var gamma: simd_float1
        var hdrBoost: simd_float1
        var artworkTransfer: UInt32 = 0
        var sampleRect = SIMD4<Float>(repeating: 0)
    }
}

private typealias TextureSize = SIMD4<Float>

extension TextureSize {
    static let zero: Self = .init(x: 0, y: 0, z: 0, w: 0)

    init(width w: Int, height h: Int) {
        self.init(width: CGFloat(w), height: CGFloat(h))
    }

    init(width w: CGFloat, height h: CGFloat) {
        let width = Float(w)
        let height = Float(h)
        self = .init(x: width, y: height, z: 1.0 / width, w: 1.0 / height)
    }
}

private struct Texture {
    var view: MTLTexture?
    var size: TextureSize = .zero
}

public enum MTLLangageVersionError: LocalizedError {
    case versionUnavailable

    public var errorDescription: String? {
        switch self {
        case .versionUnavailable:
            "The specified Metal version is unavailable for this OS or version of OpenEmuShaders"
        }
    }
}

extension MTLLanguageVersion {
    init(_ languageVersion: Compiled.LanguageVersion) throws {
        switch languageVersion {
        case .version2_4:
            if #available(macOS 12.0, iOS 15.0, *) {
                self = .version2_4
            } else {
                throw MTLLangageVersionError.versionUnavailable
            }
        case .version2_3:
            if #available(macOS 11.0, iOS 14.0, *) {
                self = .version2_3
            } else {
                throw MTLLangageVersionError.versionUnavailable
            }
        case .version2_2:
            if #available(macOS 10.15, iOS 13.0, *) {
                self = .version2_2
            } else {
                throw MTLLangageVersionError.versionUnavailable
            }
        case .version2_1:
            self = .version2_1
        }
    }
}

extension MTLPixelFormat {
    // swiftlint:disable cyclomatic_complexity
    init(_ pixelFormat: Compiled.PixelFormat) {
        switch pixelFormat {
        case .r8Unorm:
            self = .r8Unorm
        case .r8Uint:
            self = .r8Uint
        case .r8Sint:
            self = .r8Sint
        case .rg8Unorm:
            self = .rg8Unorm
        case .rg8Uint:
            self = .rg8Uint
        case .rg8Sint:
            self = .rg8Sint
        case .rgba8Unorm:
            self = .rgba8Unorm
        case .rgba8Uint:
            self = .rgba8Uint
        case .rgba8Sint:
            self = .rgba8Sint
        case .rgba8Unorm_srgb:
            self = .rgba8Unorm_srgb
        case .rgb10a2Unorm:
            self = .rgb10a2Unorm
        case .rgb10a2Uint:
            self = .rgb10a2Uint
        case .r16Uint:
            self = .r16Uint
        case .r16Sint:
            self = .r16Sint
        case .r16Float:
            self = .r16Float
        case .rg16Uint:
            self = .rg16Uint
        case .rg16Sint:
            self = .rg16Sint
        case .rg16Float:
            self = .rg16Float
        case .rgba16Uint:
            self = .rgba16Uint
        case .rgba16Sint:
            self = .rgba16Sint
        case .rgba16Float:
            self = .rgba16Float
        case .r32Uint:
            self = .r32Uint
        case .r32Sint:
            self = .r32Sint
        case .r32Float:
            self = .r32Float
        case .rg32Uint:
            self = .rg32Uint
        case .rg32Sint:
            self = .rg32Sint
        case .rg32Float:
            self = .rg32Float
        case .rgba32Uint:
            self = .rgba32Uint
        case .rgba32Sint:
            self = .rgba32Sint
        case .rgba32Float:
            self = .rgba32Float
        case .bgra8Unorm_srgb:
            self = .bgra8Unorm_srgb
        case .bgra8Unorm:
            self = .bgra8Unorm
        }
    }

    /// Returns the number of bytes per pixel for the given format; otherwise, 0 if the format is not supported
    var bytesPerPixel: Int {
        switch self {
        case .a8Unorm, .r8Unorm, .r8Unorm_srgb, .r8Snorm, .r8Uint, .r8Sint:
            1

        case .r16Unorm, .r16Snorm, .r16Uint, .r16Sint, .r16Float:
            2

        case .rg8Unorm, .rg8Unorm_srgb, .rg8Snorm, .rg8Uint, .rg8Sint, .b5g6r5Unorm, .a1bgr5Unorm, .abgr4Unorm,
             .bgr5A1Unorm:
            2

        case .r32Uint, .r32Sint, .r32Float, .rg16Unorm, .rg16Snorm, .rg16Uint, .rg16Sint, .rg16Float, .rgba8Unorm,
             .rgba8Unorm_srgb, .rgba8Snorm, .rgba8Uint, .rgba8Sint, .bgra8Unorm, .bgra8Unorm_srgb, .rgb10a2Unorm,
             .rgb10a2Uint, .rg11b10Float, .rgb9e5Float, .bgr10a2Unorm, .bgr10_xr, .bgr10_xr_srgb:
            4

        case .rg32Uint, .rg32Sint, .rg32Float, .rgba16Unorm, .rgba16Snorm, .rgba16Uint, .rgba16Sint, .rgba16Float,
             .bgra10_xr, .bgra10_xr_srgb:
            8

        case .rgba32Uint, .rgba32Sint, .rgba32Float:
            16

        case .invalid:
            0

        default:
            0
        }
    }
}

extension CGContext {
    /// Returns a context using the dimensions and contents from the image identified by the data.
    /// The context data format is compatible with BGRA8
    /// - Parameter data: The data of the source image.
    /// - Returns: a new ``CGContext`` with dimensions and contents matching the source image.
    static func makeForTexture(data: Data) -> CGContext? {
        guard
            let src = CGImageSourceCreateWithData(data as CFData, nil),
            let img = CGImageSourceCreateImageAtIndex(src, CGImageSourceGetPrimaryImageIndex(src), nil)
        else { return nil }

        guard let context = CGContext(
            data: nil,
            width: img.width,
            height: img.height,
            bitsPerComponent: 8,
            bytesPerRow: img.width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo
                .premultipliedFirst.rawValue
        )
        else { return nil }

        context.interpolationQuality = .none
        context.draw(img, in: CGRect(x: 0, y: 0, width: img.width, height: img.height))

        return context
    }
}
