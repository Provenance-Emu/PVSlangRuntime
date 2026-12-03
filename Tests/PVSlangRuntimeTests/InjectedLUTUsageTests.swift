import CoreGraphics
import Foundation
import Metal
import Testing
@testable import PVSlangRuntime

@Suite("Injected LUT texture usage", .serialized)
struct InjectedLUTUsageTests {
    private static let name = "BORDER"

    @Test("Render-target-only injected LUTs fail before drawing", arguments: [false, true])
    func rejectsRenderTargetOnlyLUT(requireLUTs: Bool) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let lut = try makeTexture(device: device, usage: .renderTarget)
        #expect(lut.usage == .renderTarget)
        let chain = try FilterChain(device: device)

        do {
            try chain.setCompiledShader(preset(), requireLUTs: requireLUTs, textures: [Self.name: lut])
            Issue.record("Preset accepted an injected LUT without shader-read usage")
        } catch FilterChain.InitError.invalidLUT(let name) {
            #expect(name == Self.name)
        }

        #expect(!chain.hasShader)
        #expect(chain.debugPassCount == 0)
    }

    @Test("Injected LUTs with compatible usage are sampled", arguments: [
        MTLTextureUsage.unknown, .shaderRead, [.shaderRead, .renderTarget]
    ])
    func samplesReadableLUT(usage: MTLTextureUsage) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let lut = try makeTexture(device: device, usage: usage)
        // Metal may report concrete usage flags for a descriptor created with .unknown.
        try drawSamplingLUT(lut, expectedPixel: 0xff4466aa)
    }

    private func drawSamplingLUT(_ lut: MTLTexture, expectedPixel: UInt32) throws {
        let device = lut.device
        let chain = try FilterChain(device: device)
        try chain.setCompiledShader(preset(), requireLUTs: true, textures: [Self.name: lut])
        let source = try makeTexture(device: device, usage: .shaderRead)
        let target = try makeTexture(device: device, usage: .renderTarget)
        let size = CGSize(width: 4, height: 4)
        chain.drawableSize = size
        chain.setSourceRect(CGRect(origin: .zero, size: size), aspect: size)
        let region = MTLRegionMake2D(0, 0, 4, 4)
        let sourcePixels = [UInt32](repeating: 0xff112244, count: 16)
        let lutPixels = [UInt32](repeating: expectedPixel, count: 16)
        source.replace(region: region, mipmapLevel: 0, withBytes: sourcePixels, bytesPerRow: 16)
        lut.replace(region: region, mipmapLevel: 0, withBytes: lutPixels, bytesPerRow: 16)

        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = target
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        let queue = try #require(device.makeCommandQueue())
        let command = try #require(queue.makeCommandBuffer())
        let encoded = chain.render(
            sourceTexture: source, commandBuffer: command, renderPassDescriptor: descriptor, requireCompleteFrame: true
        )
        try #require(encoded)
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        var actual = [UInt32](repeating: 0, count: 16)
        target.getBytes(&actual, bytesPerRow: 16, from: region, mipmapLevel: 0)
        #expect(actual == lutPixels)
    }

    private struct Preset: CompiledShaderContainer {
        let shader: Compiled.Shader

        func getLUTByName(_ name: String) throws -> Data {
            throw CompiledShaderContainerError.invalidLUTName
        }
    }

    private func preset() throws -> Preset {
        let fixture = try DirectoryCompiledShaderContainer(directory: FilterChainTests.fixture("nearest"))
        let reference = try #require(fixture.shader.passes.first)
        let lutBinding = Compiled.TextureDescriptor(
            name: Self.name, semantic: .user, binding: 0, wrap: .edge, filter: .nearest, index: 0
        )
        let pass = Compiled.ShaderPass(
            index: 0, vertexSource: reference.vertexSource, fragmentSource: reference.fragmentSource, frameCountMod: 0,
            scaleX: nil, scaleY: nil, filter: .nearest, wrapMode: .edge, format: .bgra8Unorm,
            isFeedback: false, buffers: reference.buffers, textures: [lutBinding], alias: nil
        )
        let artwork = Compiled.LUT(
            url: URL(fileURLWithPath: "/absent.png"), name: Self.name, filter: .nearest, wrapMode: .edge, isMipmap: false
        )
        return Preset(shader: Compiled.Shader(
            passes: [pass], parameters: [], luts: [artwork], historyCount: 0, languageVersion: fixture.shader.languageVersion
        ))
    }

    private func makeTexture(device: MTLDevice, usage: MTLTextureUsage) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 4, height: 4, mipmapped: false
        )
        descriptor.storageMode = .shared
        descriptor.usage = usage
        return try #require(device.makeTexture(descriptor: descriptor))
    }
}
