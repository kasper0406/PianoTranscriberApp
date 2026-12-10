//
//  PianoTranscriberUITests.swift
//  PianoTranscriberUITests
//
//  Created by Kasper Nielsen on 15/05/2024.
//

import XCTest

final class PianoTranscriberUITests: XCTestCase {

    override func setUpWithError() throws {
        // Put setup code here. This method is called before the invocation of each test method in the class.

        // In UI tests it is usually best to stop immediately when a failure occurs.
        continueAfterFailure = false

        // In UI tests it’s important to set the initial state - such as interface orientation - required for your tests before they run. The setUp method is a good place to do this.
    }

    override func tearDownWithError() throws {
        // Put teardown code here. This method is called after the invocation of each test method in the class.
    }

    func testExample() throws {
        // UI tests must launch the application that they test.
        let app = XCUIApplication()
        app.launch()

        // Use XCTAssert and related functions to verify your tests produce the correct results.
    }

    /// Regression: during playback the transport bar redraws ~10x a second, and the ••• menu
    /// used to be rebuilt with it, so taps on its items were dropped. Needs a saved transcription.
    func testMoreMenuSelectsDesignWhilePlaying() throws {
        try checkMoreMenuSelectsDesignWhilePlaying(orientation: "portrait")
    }

    func testMoreMenuSelectsDesignWhilePlayingInLandscape() throws {
        try checkMoreMenuSelectsDesignWhilePlaying(orientation: "landscape")
    }

    private func checkMoreMenuSelectsDesignWhilePlaying(orientation: String) throws {
        let app = XCUIApplication()
        app.launchArguments += ["-PTOpenFirstTranscription", "YES", "-PTAutoplay", "YES", "-PTDesign", "waterfall",
                                "-PTOrientation", orientation]
        app.launch()

        XCTAssertTrue(app.otherElements["piano-roll-waterfall"].waitForExistence(timeout: 15))
        XCTAssertTrue(app.buttons["Pause"].exists, "Playback should be running")

        for (title, id) in [("Editor", "editor"), ("Ribbon", "ribbon"), ("Waterfall", "waterfall")] {
            app.buttons["More Options"].firstMatch.tap()
            let item = app.buttons[title].firstMatch
            XCTAssertTrue(item.waitForExistence(timeout: 5), "\(title) in the menu")
            item.tap()
            XCTAssertTrue(app.otherElements["piano-roll-\(id)"].waitForExistence(timeout: 5), "Selecting \(title) while playing switches the design")
            XCTAssertTrue(app.buttons["Pause"].exists, "Still playing")
        }
    }

    /// The ••• menu's Bar Lines toggle hides and shows the score's bars (the roll's VoiceOver
    /// value names the current bar while they are shown), also while playing. Needs a saved
    /// transcription; the first open scores it (up to a minute on the simulator).
    func testBarLinesToggleHidesAndShowsTheBars() throws {
        let app = XCUIApplication()
        app.launchArguments += ["-PTOpenFirstTranscription", "YES", "-PTDesign", "editor", "-PTRollPosition", "20",
                                "-PTAutoplay", "YES"]
        app.launch()
        let roll = app.otherElements["piano-roll-editor"]
        XCTAssertTrue(roll.waitForExistence(timeout: 15))
        func showsBar() -> Bool { (roll.value as? String)?.contains("Bar ") ?? false }
        func toggle() {
            app.buttons["More Options"].firstMatch.tap()
            let item = app.descendants(matching: .any).matching(NSPredicate(format: "label == 'Bar Lines'")).firstMatch
            XCTAssertTrue(item.waitForExistence(timeout: 5), "Bar Lines in the menu")
            item.tap()
        }
        func wait(until shown: Bool, timeout: TimeInterval) -> Bool {
            let deadline = Date.now.addingTimeInterval(timeout)
            while Date.now < deadline {
                if showsBar() == shown { return true }
                RunLoop.current.run(until: .now.addingTimeInterval(0.5))
            }
            return showsBar() == shown
        }
        if !wait(until: true, timeout: 90) {
            // Hidden by an earlier run: show them.
            toggle()
            XCTAssertTrue(wait(until: true, timeout: 90), "the bars arrive")
        }
        toggle()
        XCTAssertTrue(wait(until: false, timeout: 5), "hidden")
        toggle()
        XCTAssertTrue(wait(until: true, timeout: 5), "shown again, at once")
        XCTAssertTrue(app.buttons["Pause"].exists, "still playing")
    }

    /// Share > PDF shows that the PDF is being made (the share button turns into a progress
    /// indicator, so it cannot be asked for twice), then opens the share sheet with it. Cancel
    /// stops it, and a failure is reported. Needs a saved transcription.
    func testSharePDFShowsProgressThenShareSheet() throws {
        let app = launchSheetMusic(extra: ["-PTSheetMusicPDFDelay", "2"])
        let share = app.buttons["Share"].firstMatch
        XCTAssertTrue(share.waitForExistence(timeout: 180), "the score is ready to share")

        sharePDF(app)
        XCTAssertTrue(app.staticTexts["Preparing PDF…"].waitForExistence(timeout: 2), "the screen says the PDF is being made")
        XCTAssertTrue(app.descendants(matching: .any)["Preparing PDF"].exists, "the share button shows progress")
        XCTAssertFalse(app.buttons["Share"].exists, "no second PDF can be asked for meanwhile")
        let shareSheet = app.otherElements["ActivityListView"].firstMatch
        XCTAssertTrue(shareSheet.waitForExistence(timeout: 60), "the share sheet opens with the PDF")
        XCTAssertFalse(app.staticTexts["Preparing PDF…"].exists)
    }

    func testSharePDFCanBeCancelled() throws {
        let app = launchSheetMusic(extra: ["-PTSheetMusicPDFDelay", "3"])
        XCTAssertTrue(app.buttons["Share"].firstMatch.waitForExistence(timeout: 180))
        sharePDF(app)
        let cancel = app.buttons["Cancel"].firstMatch
        XCTAssertTrue(cancel.waitForExistence(timeout: 2))
        cancel.tap()
        XCTAssertTrue(app.buttons["Share"].firstMatch.waitForExistence(timeout: 2), "the share button is back")
        XCTAssertFalse(app.staticTexts["Preparing PDF…"].exists)
        // Past the time the PDF would have taken: no share sheet opens later.
        XCTAssertFalse(app.otherElements["ActivityListView"].firstMatch.waitForExistence(timeout: 8))
    }

    func testSharePDFReportsFailure() throws {
        let app = launchSheetMusic(extra: ["-PTSheetMusicPDFDelay", "0.5", "-PTSheetMusicPDFFail", "YES"])
        XCTAssertTrue(app.buttons["Share"].firstMatch.waitForExistence(timeout: 180))
        sharePDF(app)
        let alert = app.alerts["Can't Make the PDF"]
        XCTAssertTrue(alert.waitForExistence(timeout: 10), "a failure is reported")
        alert.buttons["OK"].tap()
        XCTAssertTrue(app.buttons["Share"].firstMatch.waitForExistence(timeout: 2), "and the PDF can be asked for again")
    }

    private func launchSheetMusic(extra: [String]) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments += ["-PTOpenFirstTranscription", "YES", "-PTOpenSheetMusic", "YES"] + extra
        app.launch()
        return app
    }

    private func sharePDF(_ app: XCUIApplication) {
        app.buttons["Share"].firstMatch.tap()
        let pdf = app.buttons["PDF"].firstMatch
        XCTAssertTrue(pdf.waitForExistence(timeout: 5), "PDF in the share menu")
        pdf.tap()
    }

    func testLaunchPerformance() throws {
        if #available(macOS 10.15, iOS 13.0, tvOS 13.0, watchOS 7.0, *) {
            // This measures how long it takes to launch your application.
            measure(metrics: [XCTApplicationLaunchMetric()]) {
                XCUIApplication().launch()
            }
        }
    }
}
