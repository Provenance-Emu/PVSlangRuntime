import CoreGraphics
import Foundation
import Metal
import Testing
@testable import PVSlangRuntime

@Suite("iFly HDR presentation parity")
struct IFlyHDRParityTests {
    @Test("The opt-in keeps direct HDR shader output above reference white with live grade")
    func directHDR() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let chain = try makeChain(device: device, outputFormat: .rgba16Float)
        try chain.setCompiledShader(preset())
        let frame = try RenderFrame(device: device)

        try expectSignal(1.5, from: frame, chain: chain)
        chain.videoGrade = Self.grade
        try expectSignal(1.5, from: frame, chain: chain)

        chain.finalBlitPolicy = .automatic
        chain.shaderHDROutput = .linear
        try expectSignal(1.3584, from: frame, chain: chain)
    }

    @Test("A smaller pass uses boosted HDR and applies grade in the final blit")
    func offscreenHDR() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let chain = try makeChain(device: device, outputFormat: .rgba16Float)
        try chain.setCompiledShader(preset(scale: .absolute(size: 2)))
        let frame = try RenderFrame(device: device)

        try expectSignal(6.0977, from: frame, chain: chain)
        chain.videoGrade = Self.grade
        try expectSignal(2.5039, from: frame, chain: chain)

        chain.shaderHDROutput = .linear
        try expectSignal(1.3584, from: frame, chain: chain)
    }

    @Test("A live HDR toggle retains the loaded SDR pass format until the preset is reloaded")
    func liveHDRSwitch() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let chain = try makeChain(device: device, outputFormat: .bgra8Unorm)
        let preset = try preset()
        try chain.setCompiledShader(preset)
        let frame = try RenderFrame(device: device)
        let sdrTarget = try frame.target(.bgra8Unorm)
        let hdrTarget = try frame.target(.rgba16Float)

        let initialSDR = try frame.draw(chain, onto: sdrTarget)
        #expect(initialSDR == 1)
        try #require(chain.setOutputPixelFormat(.rgba16Float))
        try expectSignal(2.5000, from: frame, chain: chain, target: hdrTarget)
        chain.videoGrade = Self.grade
        try expectSignal(1.3809, from: frame, chain: chain, target: hdrTarget)

        try #require(chain.setOutputPixelFormat(.bgra8Unorm))
        let restoredSDR = try frame.draw(chain, onto: sdrTarget)
        #expect(restoredSDR == 1)

        try #require(chain.setOutputPixelFormat(.rgba16Float))
        try chain.setCompiledShader(preset)
        try expectSignal(1.5, from: frame, chain: chain, target: hdrTarget)
    }

    private static let grade = FilterChain.VideoGrade(brightness: 0.75, gamma: 1.5)

    private func makeChain(device: MTLDevice, outputFormat: MTLPixelFormat) throws -> FilterChain {
        let resources = try FilterChain.prepare(device: device, pixelFormat: outputFormat)
        let chain = FilterChain(resources: resources)
        chain.finalBlitPolicy = .whenPassRequiresBlit
        chain.shaderHDROutput = .boosted
        chain.drawableSize = CGSize(width: 4, height: 4)
        let source = CGSize(width: 2, height: 2)
        chain.setSourceRect(CGRect(origin: .zero, size: source), aspect: source)
        return chain
    }

    private struct ConstantPreset: CompiledShaderContainer {
        let shader: Compiled.Shader

        func getLUTByName(_ name: String) throws -> Data {
            throw CompiledShaderContainerError.invalidLUTName
        }
    }

    private func preset(scale: Compiled.ShaderPassScale? = nil) throws -> ConstantPreset {
        let fixture = try DirectoryCompiledShaderContainer(directory: FilterChainTests.fixture("nearest"))
        let reference = try #require(fixture.shader.passes.first)
        let fragment = """
        #include <metal_stdlib>
        fragment float4 main0() {
            return float4(1.5, 0.0, 0.0, 1.0);
        }
        """
        let pass = Compiled.ShaderPass(
            index: 0, vertexSource: reference.vertexSource, fragmentSource: fragment, frameCountMod: 0,
            scaleX: scale, scaleY: scale, filter: .nearest, wrapMode: .edge, format: .bgra8Unorm,
            isFeedback: false, buffers: reference.buffers, textures: [], alias: nil
        )
        return ConstantPreset(shader: Compiled.Shader(
            passes: [pass], parameters: [], luts: [], historyCount: 0, languageVersion: fixture.shader.languageVersion
        ))
    }

    private func expectSignal(_ expected: Float, from frame: RenderFrame, chain: FilterChain,
                              target: MTLTexture? = nil) throws {
        let destination = try target ?? frame.target(.rgba16Float)
        let signal = try frame.draw(chain, onto: destination)
        #expect(abs(signal - expected) <= 0.008)
    }

    private struct RenderFrame {
        let device: MTLDevice
        let queue: MTLCommandQueue
        let source: MTLTexture

        init(device: MTLDevice) throws {
            self.device = device
            queue = try #require(device.makeCommandQueue())
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .bgra8Unorm, width: 2, height: 2, mipmapped: false
            )
            descriptor.storageMode = .shared
            descriptor.usage = .shaderRead
            source = try #require(device.makeTexture(descriptor: descriptor))
        }

        func target(_ format: MTLPixelFormat) throws -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: 4, height: 4, mipmapped: false)
            descriptor.storageMode = .shared
            descriptor.usage = .renderTarget
            return try #require(device.makeTexture(descriptor: descriptor))
        }

        func draw(_ chain: FilterChain, onto target: MTLTexture) throws -> Float {
            let buffer = try #require(queue.makeCommandBuffer())
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            let encoded = chain.render(
                sourceTexture: source, commandBuffer: buffer, renderPassDescriptor: pass, requireCompleteFrame: true
            )
            try #require(encoded)
            buffer.commit()
            buffer.waitUntilCompleted()
            try #require(buffer.status == .completed, "\(String(describing: buffer.error))")

            let region = MTLRegionMake2D(1, 1, 1, 1)
            if target.pixelFormat == .rgba16Float {
                var rgba = [UInt16](repeating: 0, count: 4)
                target.getBytes(&rgba, bytesPerRow: 8, from: region, mipmapLevel: 0)
                return Float(Float16(bitPattern: rgba[0]))
            }
            var bgra = [UInt8](repeating: 0, count: 4)
            target.getBytes(&bgra, bytesPerRow: 4, from: region, mipmapLevel: 0)
            return Float(bgra[2]) / 255
        }
    }
}
