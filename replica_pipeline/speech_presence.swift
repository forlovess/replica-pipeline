import Foundation
import SoundAnalysis

class SpeechObserver: NSObject, SNResultsObserving {
    var windows: [[String: Double]] = []
    var failure: Error?

    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let result = result as? SNClassificationResult else { return }
        var values = ["start": result.timeRange.start.seconds, "duration": result.timeRange.duration.seconds]
        for label in ["speech", "whispering", "singing", "shout", "music"] {
            values[label] = result.classification(forIdentifier: label)?.confidence ?? 0
        }
        windows.append(values)
    }

    func request(_ request: SNRequest, didFailWithError error: Error) {
        failure = error
    }
}

let analyzer = try SNAudioFileAnalyzer(url: URL(fileURLWithPath: CommandLine.arguments[1]))
let observer = SpeechObserver()
let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
try analyzer.add(request, withObserver: observer)
analyzer.analyze()
if let error = observer.failure { throw error }
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: observer.windows))
