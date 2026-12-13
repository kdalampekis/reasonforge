import Foundation
import Vision

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = false
request.recognitionLanguages = ["en-US"]
request.usesCPUOnly = true
while let path = readLine() {
    autoreleasepool {
        do {
            let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path), options: [:])
            try handler.perform([request])
            let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
            print(String(data: try JSONEncoder().encode(lines), encoding: .utf8)!)
        } catch {
            print("null")
        }
        fflush(stdout)
    }
}
