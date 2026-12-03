import CoreGraphics
import Foundation
import Metal
import Testing
@testable import PVSlangRuntime

@Suite("FilterChain presentation rotation", .serialized)
struct FilterChainRotationTests {
    enum Policy: String, CaseIterable {
        case automatic
        case whenPassRequiresBlit

        var value: FilterChain.FinalBlitPolicy {
            switch self {
            case .automatic: .automatic
            case .whenPassRequiresBlit: .whenPassRequiresBlit
            }
        }
    }

    enum Route: String, CaseIterable {
        case direct
        case forcedBlit
        case formatMismatch
        case scaled
        case feedback
    }

    @Test("Presentation rotates labeled pixels once", arguments: Policy.allCases, Route.allCases)
    func rotatesOnce(policy: Policy, route: Route) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let chain = try FilterChain(device: device)
        chain.finalBlitPolicy = policy.value
        chain.diagnostics.forceOffscreenLastPass = route == .forcedBlit
        chain.drawableSize = CGSize(width: 6, height: 6)
        let sourceSize = CGSize(width: 3, height: 3)
        chain.setSourceRect(CGRect(origin: .zero, size: sourceSize), aspect: sourceSize)
        try chain.setCompiledShader(preset(route: route))

        let queue = try #require(device.makeCommandQueue())
        let source = try makeTexture(device: device, side: 3, usage: .shaderRead)
        let target = try makeTexture(device: device, side: 6, usage: .renderTarget)
        let debugTarget = try makeTexture(device: device, side: 6, usage: .renderTarget)

        // Each label occupies one source texel. The target has a 2x2 block for each label.
        let sourcePixels = (1 ... 9).map { UInt32(0xff000000) | UInt32($0) }
        source.replace(region: MTLRegionMake2D(0, 0, 3, 3), mipmapLevel: 0, withBytes: sourcePixels, bytesPerRow: 12)

        let expected: [(Float, [UInt8])] = [
            (0, [1, 2, 3, 4, 5, 6, 7, 8, 9]),
            (90, [7, 4, 1, 8, 5, 2, 9, 6, 3]),
            (270, [3, 6, 9, 2, 5, 8, 1, 4, 7])
        ]
        for (degrees, labels) in expected {
            chain.rotation = degrees
            let buffer = try #require(queue.makeCommandBuffer())
            let encoded = chain.render(
                sourceTexture: source, commandBuffer: buffer,
                renderPassDescriptor: renderPass(target), requireCompleteFrame: true
            )
            try #require(encoded)
            let usedIntermediate = chain.debugRenderPass(index: 0, commandBuffer: buffer, renderPassDescriptor: renderPass(debugTarget))
            #expect(usedIntermediate == (route != .direct))

            buffer.commit()
            buffer.waitUntilCompleted()
            try #require(buffer.status == .completed, "\(String(describing: buffer.error))")
            let actual = readLabels(from: target)
            #expect(actual == labels, "\(policy.rawValue), \(route.rawValue), \(degrees)°")
        }
    }

    private struct Preset: CompiledShaderContainer {
        let shader: Compiled.Shader

        func getLUTByName(_ name: String) throws -> Data {
            throw CompiledShaderContainerError.invalidLUTName
        }
    }

    private func preset(route: Route) throws -> Preset {
        let fixture = try DirectoryCompiledShaderContainer(directory: FilterChainTests.fixture("nearest"))
        let reference = try #require(fixture.shader.passes.first)
        let scale: Compiled.ShaderPassScale? = route == .scaled ? .absolute(size: 3) : nil
        let pass = Compiled.ShaderPass(
            index: 0, vertexSource: reference.vertexSource, fragmentSource: reference.fragmentSource,
            frameCountMod: reference.frameCountMod, scaleX: scale, scaleY: scale, filter: reference.filter,
            wrapMode: reference.wrapMode, format: route == .formatMismatch ? .rgba8Unorm : .bgra8Unorm,
            isFeedback: route == .feedback, buffers: reference.buffers, textures: reference.textures, alias: nil
        )
        return Preset(shader: Compiled.Shader(
            passes: [pass], parameters: [], luts: [], historyCount: 0, languageVersion: fixture.shader.languageVersion
        ))
    }

    private func makeTexture(device: MTLDevice, side: Int, usage: MTLTextureUsage) throws -> MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: side, height: side, mipmapped: false
        )
        descriptor.storageMode = .shared
        descriptor.usage = usage
        return try #require(device.makeTexture(descriptor: descriptor))
    }

    private func renderPass(_ target: MTLTexture) -> MTLRenderPassDescriptor {
        let descriptor = MTLRenderPassDescriptor()
        descriptor.colorAttachments[0].texture = target
        descriptor.colorAttachments[0].loadAction = .clear
        descriptor.colorAttachments[0].storeAction = .store
        return descriptor
    }

    private func readLabels(from target: MTLTexture) -> [UInt8] {
        var pixels = [UInt32](repeating: 0, count: 36)
        target.getBytes(&pixels, bytesPerRow: 24, from: MTLRegionMake2D(0, 0, 6, 6), mipmapLevel: 0)
        var labels: [UInt8] = []
        for row in [1, 3, 5] {
            for column in [1, 3, 5] {
                labels.append(UInt8(truncatingIfNeeded: pixels[row * 6 + column]))
            }
        }
        return labels
    }
}
