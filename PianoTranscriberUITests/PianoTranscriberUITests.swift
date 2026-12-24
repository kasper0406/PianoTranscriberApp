//
//  PianoTranscriberUITests.swift
//  PianoTranscriberUITests
//
//  Created by Kasper Nielsen on 15/05/2024.
//

import XCTest

final class PianoTranscriberUITests: XCTestCase {

    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    /// The app with a library of its own that holds one transcription (`-PTSampleLibrary`), which
    /// it opens. What the simulator has saved is neither needed nor touched. The device counts as one
    /// with enough memory to score without asking.
    private func appOpeningTheSample(_ arguments: [String]) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments += ["-PTSampleLibrary", "YES", "-PTOpenFirstTranscription", "YES", "-PTScoringMemory", "8000"] + arguments
        return app
    }

    /// Regression: during playback the transport bar redraws ~10x a second, and the ••• menu
    /// used to be rebuilt with it, so taps on its items were dropped.
    func testMoreMenuSelectsDesignWhilePlaying() throws {
        try checkMoreMenuSelectsDesignWhilePlaying(orientation: "portrait")
    }

    func testMoreMenuSelectsDesignWhilePlayingInLandscape() throws {
        try checkMoreMenuSelectsDesignWhilePlaying(orientation: "landscape")
    }

    private func checkMoreMenuSelectsDesignWhilePlaying(orientation: String) throws {
        let app = appOpeningTheSample(["-PTAutoplay", "YES", "-PTDesign", "waterfall", "-PTOrientation", orientation])
        app.launch()

        XCTAssertTrue(app.otherElements["piano-roll-waterfall"].waitForExistence(timeout: 15))
        XCTAssertTrue(app.buttons["Pause"].exists, "Playback should be running")

        for (title, id) in [("Editor", "editor"), ("Ribbon", "ribbon"), ("Waterfall", "waterfall")] {
            app.buttons["More Options"].firstMatch.tap()
            let item = app.buttons[title].firstMatch
            // By what it shows first: the audio source in landscape, the designs in portrait.
            let menu = app.collectionViews.containing(NSPredicate(format: "label IN {'Midi', 'Waterfall'}")).firstMatch
            XCTAssertTrue(menu.waitForExistence(timeout: 5), "the menu opens")
            // In landscape the menu is taller than the screen and its last items are not there
            // until it is scrolled.
            if !item.exists { menu.swipeUp() }
            XCTAssertTrue(item.waitForExistence(timeout: 5), "\(title) in the menu")
            item.tap()
            XCTAssertTrue(app.otherElements["piano-roll-\(id)"].waitForExistence(timeout: 5), "Selecting \(title) while playing switches the design")
            XCTAssertTrue(app.buttons["Pause"].exists, "Still playing")
        }
    }

    /// Leaving the player releases its audio. Coming back, from the sheet music pushed over it or
    /// by opening it again from the library, makes it playable, also when it was left mid-flick.
    func testLeavingThePlayerAndComingBack() throws {
        let app = appOpeningTheSample(["-PTDesign", "editor", "-PTRollPosition", "20"])
        app.launch()
        let roll = app.otherElements["piano-roll-editor"]
        XCTAssertTrue(roll.waitForExistence(timeout: 15))
        XCTAssertTrue(try XCTUnwrap(roll.value as? String).hasPrefix("20 seconds"))

        app.buttons["Sheet Music"].firstMatch.tap()
        XCTAssertTrue(roll.waitForNonExistence(timeout: 10), "the sheet covers the player")
        app.navigationBars.buttons.element(boundBy: 0).tap()
        XCTAssertTrue(roll.waitForExistence(timeout: 10))
        XCTAssertTrue(try XCTUnwrap(roll.value as? String).hasPrefix("20 seconds"), "where it was")
        app.buttons["Play"].firstMatch.tap()
        XCTAssertTrue(app.buttons["Pause"].waitForExistence(timeout: 10), "it plays")

        // Playing, a flick holds playback and resumes it when the coast ends: leave before that.
        roll.swipeLeft(velocity: .fast)
        app.navigationBars.buttons.element(boundBy: 0).tap()
        let row = app.cells.firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 10), "the library")
        row.tap()
        XCTAssertTrue(roll.waitForExistence(timeout: 10))
        XCTAssertTrue(app.buttons["Play"].waitForExistence(timeout: 5), "opened again, not playing")
        XCTAssertFalse(app.alerts.firstMatch.exists)
        app.buttons["Play"].firstMatch.tap()
        XCTAssertTrue(app.buttons["Pause"].waitForExistence(timeout: 10), "it plays")
    }

    /// The ••• menu's Bar Lines toggle hides and shows the score's bars (the roll's VoiceOver
    /// value names the current bar while they are shown), also while playing.
    /// The piece is scored first (up to a minute on the simulator).
    func testBarLinesToggleHidesAndShowsTheBars() throws {
        let app = appOpeningTheSample(["-PTDesign", "editor", "-PTRollPosition", "20"])
        app.launch()
        let roll = app.otherElements["piano-roll-editor"]
        XCTAssertTrue(roll.waitForExistence(timeout: 15))
        func wait(until shown: Bool, timeout: TimeInterval) -> Bool {
            let isShown = NSPredicate { _, _ in ((roll.value as? String)?.contains("Bar ") ?? false) == shown }
            return XCTWaiter().wait(for: [XCTNSPredicateExpectation(predicate: isShown, object: nil)], timeout: timeout) == .completed
        }
        func openMenu() -> XCUIElement {
            app.buttons["More Options"].firstMatch.tap()
            let item = app.descendants(matching: .any).matching(NSPredicate(format: "label == 'Bar Lines'")).firstMatch
            XCTAssertTrue(item.waitForExistence(timeout: 5), "Bar Lines in the menu")
            return item
        }
        // The choice is saved: an earlier run may have left the bars hidden.
        let item = openMenu()
        if item.isSelected {
            // Closes the menu.
            app.coordinate(withNormalizedOffset: CGVector(dx: 0.1, dy: 0.3)).tap()
        } else {
            item.tap()
        }
        XCTAssertTrue(wait(until: true, timeout: 180), "the bars arrive")

        app.buttons["Play"].firstMatch.tap()
        openMenu().tap()
        XCTAssertTrue(wait(until: false, timeout: 5), "hidden")
        openMenu().tap()
        XCTAssertTrue(wait(until: true, timeout: 5), "shown again, at once")
        XCTAssertTrue(app.buttons["Pause"].exists, "still playing")
    }

    /// Share > PDF shows that the PDF is being made (the share button turns into a progress
    /// indicator, so it cannot be asked for twice), then opens the share sheet with it. Cancel
    /// stops it, and a failure is reported.
    func testSharePDFShowsProgressThenShareSheet() throws {
        // Long enough for the menu to close and the screen to be looked at on a busy Mac.
        let app = launchSheetMusic(extra: ["-PTSheetMusicPDFDelay", "6"])
        let share = app.buttons["Share"].firstMatch
        XCTAssertTrue(share.waitForExistence(timeout: 180), "the score is ready to share")

        sharePDF(app)
        XCTAssertTrue(app.staticTexts["Preparing PDF…"].waitForExistence(timeout: 5), "the screen says the PDF is being made")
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
        let app = appOpeningTheSample(["-PTOpenSheetMusic", "YES"] + extra)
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
