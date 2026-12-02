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

    func testLaunchPerformance() throws {
        if #available(macOS 10.15, iOS 13.0, tvOS 13.0, watchOS 7.0, *) {
            // This measures how long it takes to launch your application.
            measure(metrics: [XCTApplicationLaunchMetric()]) {
                XCUIApplication().launch()
            }
        }
    }
}
