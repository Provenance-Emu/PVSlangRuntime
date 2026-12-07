import CoreGraphics
import Foundation
import Testing
@testable import PVSlangRuntime

@Suite("Rescaling a compiled shader's passes")
struct PassRescaleTests {
    private func shader(aliases: [String?]) throws -> Compiled.Shader {
        let fixture = try DirectoryCompiledShaderContainer(directory: FilterChainTests.fixture("nearest"))
        let reference = try #require(fixture.shader.passes.first)
        let passes = aliases.enumerated().map { index, alias in
            Compiled.ShaderPass(
                index: index, vertexSource: reference.vertexSource, fragmentSource: reference.fragmentSource,
                frameCountMod: 2, scaleX: .source(scale: 1), scaleY: .source(scale: 1), filter: .linear,
                wrapMode: .edge, format: .bgra8Unorm, isFeedback: index == 1, buffers: reference.buffers,
                textures: reference.textures, alias: alias
            )
        }
        return Compiled.Shader(passes: passes, parameters: fixture.shader.parameters, luts: [], historyCount: 1,
                               languageVersion: fixture.shader.languageVersion)
    }

    @Test("Only the listed passes' sizes change")
    func changesOnlyTheScales() throws {
        let original = try shader(aliases: [nil, "light", "picture"])
        let rescaled = try #require(original.rescalingPasses([
            .init(index: 1, expectedAlias: "light", scale: .source(scale: 0.5)),
            .init(index: 2, scaleX: .viewport(scale: 0.5), scaleY: .viewport(scale: 0.75)),
        ]))

        #expect(rescaled.passes[0].scaleX == .source(scale: 1))
        #expect(rescaled.passes[1].scaleX == .source(scale: 0.5))
        #expect(rescaled.passes[1].scaleY == .source(scale: 0.5))
        #expect(rescaled.passes[2].scaleX == .viewport(scale: 0.5))
        #expect(rescaled.passes[2].scaleY == .viewport(scale: 0.75))
        #expect(rescaled.historyCount == original.historyCount)
        #expect(rescaled.languageVersion == original.languageVersion)
        #expect(rescaled.parameters.map(\.name) == original.parameters.map(\.name))
        for (after, before) in zip(rescaled.passes, original.passes) {
            #expect(after.index == before.index)
            #expect(after.alias == before.alias)
            #expect(after.vertexSource == before.vertexSource)
            #expect(after.fragmentSource == before.fragmentSource)
            #expect(after.frameCountMod == before.frameCountMod)
            #expect(after.isFeedback == before.isFeedback)
            #expect(after.filter == before.filter)
            #expect(after.wrapMode == before.wrapMode)
            #expect(after.format == before.format)
            #expect(after.textures.map(\.name) == before.textures.map(\.name))
            #expect(after.buffers.map(\.size) == before.buffers.map(\.size))
        }
    }

    @Test("A change written for another preset is refused")
    func refusesAnotherLayout() throws {
        let original = try shader(aliases: [nil, "light"])
        #expect(original.rescalingPasses([.init(index: 1, expectedAlias: "glow", scale: .source(scale: 0.5))]) == nil)
        #expect(original.rescalingPasses([.init(index: 0, expectedAlias: "light", scale: .source(scale: 0.5))]) == nil)
        #expect(original.rescalingPasses([.init(index: 2, scale: .source(scale: 0.5))]) == nil)
        #expect(original.rescalingPasses([.init(index: -1, scale: .source(scale: 0.5))]) == nil)
        #expect(original.rescalingPasses([
            .init(index: 0, scale: .source(scale: 0.5)), .init(index: 0, scale: .source(scale: 0.25)),
        ]) == nil)
    }

    @Test("A rescaled shader survives its coding")
    func codingKeepsTheNewScale() throws {
        let rescaled = try #require(try shader(aliases: [nil, "light"]).rescalingPasses([
            .init(index: 0, scale: .source(scale: 0.5)),
        ]))
        let data = try JSONEncoder().encode(rescaled)
        let decoded = try JSONDecoder().decode(Compiled.Shader.self, from: data)
        #expect(decoded.passes[0].scaleX == .source(scale: 0.5))
        #expect(decoded.passes[1].scaleX == .source(scale: 1))
    }
}
