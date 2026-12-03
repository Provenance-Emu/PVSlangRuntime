import Foundation
import Metal
import PVSlangRuntime
import Testing

@Suite("Picture aperture")
struct ApertureTests {
    @Test func strictPresetAcceptsResidentCabinetArtwork() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let fixture = FilterChainTests.fixture("nearest").appendingPathComponent("shader.json")
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: fixture))
        var shader = try #require(json as? [String: Any])
        shader["luts"] = [["name": "BORDER", "url": "absent.png", "filter": "nearest",
                           "wrapMode": "edge", "isMipmap": false]]
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try JSONSerialization.data(withJSONObject: shader).write(to: directory.appendingPathComponent("shader.json"))
        let preset = try DirectoryCompiledShaderContainer(directory: directory)
        let chain = try FilterChain(device: device)
        #expect(throws: (any Error).self) { try chain.setCompiledShader(preset, requireLUTs: true) }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 4, height: 4, mipmapped: false)
        let artwork = try #require(device.makeTexture(descriptor: descriptor))
        try chain.setCompiledShader(preset, requireLUTs: true, textures: ["BORDER": artwork])
        #expect(chain.hasShader)
    }

    @Test func offCentrePicturePreservesBackground() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let chain = try FilterChain(device: device)
        let textureDescriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: 8, height: 8, mipmapped: false)
        textureDescriptor.storageMode = .shared
        textureDescriptor.usage = [.shaderRead, .renderTarget]
        func texture(_ color: UInt32) throws -> MTLTexture {
            let texture = try #require(device.makeTexture(descriptor: textureDescriptor))
            let bytes = [UInt32](repeating: color, count: 64)
            bytes.withUnsafeBytes {
                texture.replace(region: MTLRegionMake2D(0, 0, 8, 8), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: 32)
            }
            return texture
        }
        let foreground = try texture(0xff224466)
        let background = try texture(0xff113355)
        let target = try texture(0)
        let preset = try DirectoryCompiledShaderContainer(directory: FilterChainTests.fixture("nearest"))
        try chain.setCompiledShader(preset)
        chain.drawableSize = CGSize(width: 8, height: 8)
        chain.setSourceRect(CGRect(x: 0, y: 0, width: 8, height: 8), aspect: chain.drawableSize)
        chain.outputRect = CGRect(x: 1, y: 3, width: 4, height: 2)
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        let command = try #require(device.makeCommandQueue()?.makeCommandBuffer())
        let encoded = chain.render(sourceTexture: foreground, commandBuffer: command, renderPassDescriptor: pass,
                                   requireCompleteFrame: true, background: background)
        try #require(encoded)
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        var actual = [UInt32](repeating: 0, count: 64)
        actual.withUnsafeMutableBytes {
            target.getBytes($0.baseAddress!, bytesPerRow: 32, from: MTLRegionMake2D(0, 0, 8, 8), mipmapLevel: 0)
        }
        let expected: [UInt32] = (0..<64).map { (1..<5).contains($0 % 8) && (3..<5).contains($0 / 8) ? 0xff224466 : 0xff113355 }
        #expect(actual == expected)
    }
}
