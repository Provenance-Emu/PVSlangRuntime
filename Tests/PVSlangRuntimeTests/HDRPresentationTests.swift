import CoreGraphics
import Metal
import Testing
@testable import PVSlangRuntime

@Suite("HDR presentation")
struct HDRPresentationTests {
    @Test("The final blit converts sRGB to linear, applies paper white once and grades the result")
    func hdrBlit() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let chain = try FilterChain(device: device)
        chain.setOutputPixelFormat(.rgba16Float)
        let size = CGSize(width: 2, height: 2)
        chain.drawableSize = size
        chain.setSourceRect(CGRect(origin: .zero, size: size), aspect: size)

        let sourceDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: 2, height: 2, mipmapped: false)
        sourceDescriptor.storageMode = .shared
        sourceDescriptor.usage = .shaderRead
        let source = try #require(device.makeTexture(descriptor: sourceDescriptor))
        // Blue is zero, green is half-intensity sRGB and red is SDR reference white.
        let pixels: [UInt8] = Array(repeating: [0, 128, 255, 255], count: 4).flatMap { $0 }
        source.replace(region: MTLRegionMake2D(0, 0, 2, 2), mipmapLevel: 0, withBytes: pixels, bytesPerRow: 8)

        let targetDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba16Float, width: 2, height: 2, mipmapped: false)
        targetDescriptor.storageMode = .shared
        targetDescriptor.usage = .renderTarget
        let target = try #require(device.makeTexture(descriptor: targetDescriptor))
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        let queue = try #require(device.makeCommandQueue())

        func checkPixels(brightness: Float, expectedBoost: Float) throws {
            chain.setVideoGrade(brightness: brightness, gamma: 1)
            let buffer = try #require(queue.makeCommandBuffer())
            try #require(chain.render(sourceTexture: source, commandBuffer: buffer, renderPassDescriptor: pass))
            buffer.commit()
            buffer.waitUntilCompleted()
            try #require(buffer.status == .completed)
            var rgba = [UInt16](repeating: 0, count: 4)
            target.getBytes(&rgba, bytesPerRow: 8, from: MTLRegionMake2D(0, 0, 1, 1), mipmapLevel: 0)
            let expected: [Float] = [expectedBoost * brightness, pow(128 / Float(255), 2.2) * expectedBoost * brightness, 0, 1]
            for (bits, value) in zip(rgba, expected) {
                #expect(abs(Float(Float16(bitPattern: bits)) - value) < 0.003)
            }
        }

        try checkPixels(brightness: 1, expectedBoost: 2.5)
        try checkPixels(brightness: 0.5, expectedBoost: 2.5)

        let preset = try DirectoryCompiledShaderContainer(directory: FilterChainTests.fixture("nearest"))
        try chain.setCompiledShader(preset)
        chain.finalBlitPolicy = .always
        chain.shaderHDROutput = .linear
        try checkPixels(brightness: 1, expectedBoost: 1)
        chain.shaderHDROutput = .boosted
        chain.setHDRPaperWhiteScale(1.5)
        try checkPixels(brightness: 1, expectedBoost: 1.5)
    }
}
