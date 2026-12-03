import Metal
import PVSlangRuntime
import Testing

@Suite("SDR artwork transfer")
struct SDRArtworkTests {
    @Test func encodedGraySurvivesAllEightBitSourceAndTargetPairs() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let chain = try FilterChain(device: device)
        chain.drawableSize = CGSize(width: 4, height: 4)
        chain.setSourceRect(CGRect(x: 0, y: 0, width: 4, height: 4), aspect: chain.drawableSize)
        chain.outputRect = CGRect(x: 1, y: 1, width: 2, height: 2)
        // The user's video grade applies only to the foreground.
        chain.setVideoGrade(brightness: 0.5, gamma: 1.5)
        func texture(_ format: MTLPixelFormat, _ usage: MTLTextureUsage) throws -> MTLTexture {
            let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: 4, height: 4, mipmapped: false)
            descriptor.usage = usage
            descriptor.storageMode = .shared
            return try #require(device.makeTexture(descriptor: descriptor))
        }
        let picture = try texture(.bgra8Unorm, .shaderRead)
        let formats: [MTLPixelFormat] = [.bgra8Unorm, .rgba8Unorm, .bgra8Unorm_srgb, .rgba8Unorm_srgb]
        for sourceFormat in formats {
            let artwork = try texture(sourceFormat, .shaderRead)
            let values: [UInt8] = [4, 10, 128, 220]
            let pixels = (0..<16).map { index in 0xff000000 | (UInt32(values[index % 4]) * 0x010101) }
            pixels.withUnsafeBytes {
                artwork.replace(region: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 16)
            }
            for targetFormat in formats {
                let target = try texture(targetFormat, .renderTarget)
                try #require(chain.setOutputPixelFormat(targetFormat))
                let pass = MTLRenderPassDescriptor()
                pass.colorAttachments[0].texture = target
                pass.colorAttachments[0].loadAction = .clear
                pass.colorAttachments[0].storeAction = .store
                let command = try #require(queue.makeCommandBuffer())
                try #require(chain.render(sourceTexture: picture, commandBuffer: command, renderPassDescriptor: pass, background: artwork))
                command.commit()
                command.waitUntilCompleted()
                try #require(command.status == .completed)
                var result = [UInt8](repeating: 0, count: 16)
                target.getBytes(&result, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 1), mipmapLevel: 0)
                for (i, value) in values.enumerated() {
                    #expect(abs(Int(result[i * 4]) - Int(value)) <= 1, "source \(sourceFormat.rawValue) target \(targetFormat.rawValue)")
                }
            }
        }
    }
}
