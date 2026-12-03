// swift-tools-version: 6.0
import Foundation
import PackageDescription

// The release workflow stamps this declaration on the tagged commit.
let binaryRelease: (version: String, checksums: [String: String])? = ("1.0.0", ["PVSlangRuntime": "9992718fe68f9590d64bd3dce1d62305358e945cb3cae2dc695b87bcab26ee30"])
let environment = ProcessInfo.processInfo.environment
let buildFromSource = binaryRelease == nil || environment["PV_BUILD_FROM_SOURCE"] != nil
let buildingRelease = environment["PV_XCFRAMEWORK_BUILD"] != nil
let runtime = "PVSlangRuntime"

let binaryTargets: [Target] = binaryRelease.map { release in
    release.checksums.sorted { $0.key < $1.key }.map { module, checksum in
        .binaryTarget(
            name: module,
            url: "https://github.com/Provenance-Emu/PVSlangRuntime/releases/download/\(release.version)/\(module).xcframework.zip",
            checksum: checksum
        )
    }
} ?? []

let package = Package(
    name: runtime,
    platforms: [
        .iOS(.v17), .tvOS(.v17), .macOS(.v14), .macCatalyst(.v17), .visionOS(.v1)
    ],
    products: [.library(name: runtime, type: buildingRelease && buildFromSource ? .dynamic : nil, targets: [runtime])],
    targets: buildFromSource ? [
        .target(name: runtime, resources: [.process("Resources")])
    ] + (buildingRelease ? [] : [
        .testTarget(name: "PVSlangRuntimeTests", dependencies: ["PVSlangRuntime"], resources: [.copy("Fixtures")])
    ]) : binaryTargets,
    swiftLanguageModes: [.v5]
)
