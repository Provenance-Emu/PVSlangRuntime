import Metal
import Testing
@testable import PVSlangRuntime

@Suite("Raw fallback source window")
struct FallbackCropTests {
    @Test(arguments: [false, true], [false, true])
    func cropMatchesIsolatedTexture(linear: Bool, flip: Bool) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        func texture(_ side: Int, pixels: [UInt32]? = nil) throws -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: side,
                                                                       height: side, mipmapped: false)
            descriptor.storageMode = .shared
            descriptor.usage = [.shaderRead, .renderTarget]
            let texture = try #require(device.makeTexture(descriptor: descriptor))
            pixels?.withUnsafeBytes {
                texture.replace(region: MTLRegionMake2D(0, 0, side, side), mipmapLevel: 0,
                                withBytes: $0.baseAddress!, bytesPerRow: side * 4)
            }
            return texture
        }
        let colors: [UInt32] = [0xff202020, 0xff505050, 0xff909090, 0xffc0c0c0]
        let isolated = try texture(2, pixels: colors)
        var padded = [UInt32](repeating: 0xffff0000, count: 16)
        padded[5...6] = colors[0...1]
        padded[9...10] = colors[2...3]
        let larger = try texture(4, pixels: padded)
        let chain = try FilterChain(device: device)
        chain.finalBlitLinear = linear
        chain.drawableSize = CGSize(width: 8, height: 8)
        func render(_ source: MTLTexture, origin: Int, requireComplete: Bool = false) throws -> [UInt32]? {
            let target = try texture(8)
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = target
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            chain.setSourceRect(CGRect(x: origin, y: origin, width: 2, height: 2), aspect: chain.drawableSize)
            let command = try #require(queue.makeCommandBuffer())
            let encoded = chain.render(sourceTexture: source, commandBuffer: command, renderPassDescriptor: pass,
                                       flipVertically: flip, requireCompleteFrame: requireComplete)
            command.commit()
            command.waitUntilCompleted()
            try #require(command.status == .completed)
            guard encoded else { return nil }
            var result = [UInt32](repeating: 0, count: 64)
            result.withUnsafeMutableBytes {
                target.getBytes($0.baseAddress!, bytesPerRow: 32, from: MTLRegionMake2D(0, 0, 8, 8), mipmapLevel: 0)
            }
            return result
        }

        let whole = try #require(try render(isolated, origin: 0))
        #expect(whole.first == colors[flip ? 2 : 0])
        #expect(whole.last == colors[flip ? 1 : 3])
        let cropped = try render(larger, origin: 1)
        #expect(cropped == whole)

        // Fail an intermediate pass allocation and exercise the same fallback with a preset active.
        try chain.setCompiledShader(DirectoryCompiledShaderContainer(directory: FilterChainTests.fixture("linear-gamma-correct")))
        chain.renderTargetBudget = 0
        let strict = try render(larger, origin: 1, requireComplete: true)
        #expect(strict == nil)
        let fallback = try render(larger, origin: 1)
        #expect(fallback == whole)
    }
}
