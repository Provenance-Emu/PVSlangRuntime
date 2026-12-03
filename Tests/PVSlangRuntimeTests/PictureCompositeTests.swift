import Metal
import Testing
import PVSlangRuntime

@Suite("Cropped picture")
struct PictureCompositeTests {
    @Test func validatesSourceAndDrawsIntoTheSelectedMip() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let compositor = try MetalPictureCompositor(device: device, pixelFormat: .bgra8Unorm)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 8, height: 4, mipmapped: true)
        descriptor.storageMode = .shared
        descriptor.usage = .renderTarget
        let target = try #require(device.makeTexture(descriptor: descriptor))
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].level = 1
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store

        let command = try #require(device.makeCommandQueue()?.makeCommandBuffer())
        let crop = CGRect(x: 0, y: 0, width: 4, height: 2)
        func encode(_ source: MTLTexture, to destination: CGRect) -> Bool {
            compositor.render(source, sourceRect: crop, destination: destination, commandBuffer: command, renderPassDescriptor: pass)
        }
        let renderOnly = try #require(device.makeTexture(descriptor: descriptor))
        #expect(!encode(renderOnly, to: crop))
        descriptor.textureType = .type2DArray
        descriptor.arrayLength = 2
        descriptor.usage = .shaderRead
        let array = try #require(device.makeTexture(descriptor: descriptor))
        #expect(!encode(array, to: crop))
        descriptor.textureType = .type2D
        descriptor.arrayLength = 1
        descriptor.usage = [] // Metal's unspecified usage allows sampling.
        let source = try #require(device.makeTexture(descriptor: descriptor))
        let pixels = (1...8).map { UInt32(0xff000000) | UInt32($0) }
        pixels.withUnsafeBytes {
            source.replace(region: MTLRegionMake2D(0, 0, 4, 2), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 16)
        }
        #expect(!encode(source, to: CGRect(x: 0, y: 0, width: 8, height: 4)))
        try #require(encode(source, to: crop))
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        var actual = [UInt32](repeating: 0, count: 8)
        actual.withUnsafeMutableBytes {
            target.getBytes($0.baseAddress!, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 2), mipmapLevel: 1)
        }
        #expect(actual == pixels)
    }

    @Test func cropFlipAndOffsetPreserveTexels() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let blitter = try MetalPictureCompositor(device: device, pixelFormat: .bgra8Unorm)
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 4, height: 4, mipmapped: false)
        descriptor.storageMode = .shared
        descriptor.usage = [.shaderRead, .renderTarget]
        let source = try #require(device.makeTexture(descriptor: descriptor))
        let target = try #require(device.makeTexture(descriptor: descriptor))
        let colours = (1...16).map { UInt32(0xff000000) | UInt32($0) }
        colours.withUnsafeBytes {
            source.replace(region: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 16)
        }
        let command = try #require(device.makeCommandQueue()?.makeCommandBuffer())
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1)
        pass.colorAttachments[0].storeAction = .store
        let encoded = blitter.render(source, sourceRect: CGRect(x: 1, y: 1, width: 2, height: 2),
                                     destination: CGRect(x: 0, y: 2, width: 2, height: 2), flipVertically: true,
                                     commandBuffer: command, renderPassDescriptor: pass)
        try #require(encoded)
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        var result = [UInt32](repeating: 0, count: 16)
        result.withUnsafeMutableBytes {
            target.getBytes($0.baseAddress!, bytesPerRow: 16, from: MTLRegionMake2D(0, 0, 4, 4), mipmapLevel: 0)
        }
        var expected = [UInt32](repeating: 0xff000000, count: 16)
        expected[8...9] = colours[9...10]
        expected[12...13] = colours[5...6]
        #expect(result == expected)
    }
}
