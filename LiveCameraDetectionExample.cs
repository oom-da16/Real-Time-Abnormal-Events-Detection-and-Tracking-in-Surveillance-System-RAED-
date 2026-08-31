// ============================================================================
// LiveCameraDetectionExample.cs
// 
// Standalone C# example demonstrating the correct detection pipeline:
//   1. Capture frame from live camera
//   2. Send frame to the event detection model
//   3. Classify the event type
//   4. Check if the event type is in the abnormal list
//   5. Trigger alert ONLY if the event is abnormal
//
// This file is for reference only — it is NOT compiled into the project.
// ============================================================================

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading;
using Emgu.CV;
using Emgu.CV.CvEnum;
using Emgu.CV.Structure;

namespace LiveCameraDetectionExample
{
    // ─────────────────────────────────────────────────────
    // Data structures
    // ─────────────────────────────────────────────────────

    /// <summary>
    /// Result of classifying a single frame (or set of frames).
    /// </summary>
    class DetectionResult
    {
        public string EventType { get; set; }    // "Violence", "Covering camera", etc.
        public double Confidence { get; set; }    // 0.0–1.0
        public DateTime Timestamp { get; set; }
        public int CameraId { get; set; }
    }

    /// <summary>
    /// Configuration for the detection pipeline.
    /// </summary>
    class DetectionConfig
    {
        /// <summary>Minimum confidence to trigger alert (0-1).</summary>
        public double ConfidenceThreshold { get; set; } = 0.6;

        /// <summary>Number of consecutive frames that must agree before alert.</summary>
        public int RequiredConsecutiveFrames { get; set; } = 3;

        /// <summary>Minimum optical flow magnitude to consider as real motion.</summary>
        public double MinMotionMagnitude { get; set; } = 50.0;

        /// <summary>Cooldown between alerts of the same type (ms).</summary>
        public int AlertCooldownMs { get; set; } = 3000;

        /// <summary>The abnormal event types we want to alert on.</summary>
        public HashSet<string> AbnormalEventTypes { get; set; } = new HashSet<string>
        {
            "Violence",
            "Covering camera",
            "Choking",
            "Lying down",
            "Running",
            "Motion"
        };
    }

    // ─────────────────────────────────────────────────────
    // Main detection pipeline
    // ─────────────────────────────────────────────────────

    class Program
    {
        static void Main(string[] args)
        {
            var config = new DetectionConfig();

            // Initialize cameras
            using (var camera0 = new VideoCapture(0))
            using (var camera1 = new VideoCapture(1))
            {
                if (!camera0.IsOpened || !camera1.IsOpened)
                {
                    Console.WriteLine("ERROR: Cannot open cameras.");
                    return;
                }

                Console.WriteLine("Cameras initialized. Starting detection...");

                // Run detection loops (in production, these would be on separate threads)
                var cam0Thread = new Thread(() => DetectionLoop(camera0, 0, config));
                var cam1Thread = new Thread(() => DetectionLoop(camera1, 1, config));

                cam0Thread.IsBackground = true;
                cam1Thread.IsBackground = true;

                cam0Thread.Start();
                cam1Thread.Start();

                Console.WriteLine("Press Enter to stop...");
                Console.ReadLine();
            }
        }

        /// <summary>
        /// Main detection loop for one camera. This is the CORRECT pipeline:
        ///   Capture → Classify → Filter → Alert (only if abnormal)
        /// </summary>
        static void DetectionLoop(VideoCapture camera, int cameraId, DetectionConfig config)
        {
            Mat previousFrame = null;
            var recentEvents = new Queue<string>();
            var lastAlertTime = new Dictionary<string, DateTime>();
            int frameCount = 0;

            while (true)
            {
                try
                {
                    // ─── Step 1: Capture frame from live camera ───
                    Mat currentFrame = camera.QueryFrame();
                    if (currentFrame == null || currentFrame.IsEmpty)
                    {
                        Thread.Sleep(10);
                        continue;
                    }

                    frameCount++;

                    // Skip processing on some frames to reduce CPU usage
                    if (frameCount % 5 != 0)
                    {
                        if (previousFrame != null) previousFrame.Dispose();
                        previousFrame = currentFrame;
                        Thread.Sleep(10);
                        continue;
                    }

                    // ─── Step 2: Send frame to event detection model ───
                    DetectionResult result = ClassifyFrame(
                        currentFrame, previousFrame, cameraId, config);

                    Console.WriteLine($"[Camera {cameraId}] Frame {frameCount}: " +
                        $"{result.EventType} (confidence: {result.Confidence:P0})");

                    // ─── Step 3: Check if event type is abnormal ───
                    if (!config.AbnormalEventTypes.Contains(result.EventType))
                    {
                        // Normal event — do NOT trigger alert
                        Console.WriteLine($"  → Normal event, no alert.");
                        RecordEvent(recentEvents, "Normal", config.RequiredConsecutiveFrames);
                    }
                    else
                    {
                        // ─── Step 4: Apply confidence threshold ───
                        if (result.Confidence < config.ConfidenceThreshold)
                        {
                            Console.WriteLine($"  → Low confidence ({result.Confidence:P0} < " +
                                $"{config.ConfidenceThreshold:P0}), suppressed.");
                            RecordEvent(recentEvents, "Normal", config.RequiredConsecutiveFrames);
                        }
                        else
                        {
                            // ─── Step 5: Multi-frame validation ───
                            RecordEvent(recentEvents, result.EventType, config.RequiredConsecutiveFrames);

                            if (HasConsecutiveAgreement(recentEvents, result.EventType, 
                                    config.RequiredConsecutiveFrames))
                            {
                                // ─── Step 6: Alert cooldown check ───
                                if (lastAlertTime.ContainsKey(result.EventType) &&
                                    (DateTime.Now - lastAlertTime[result.EventType]).TotalMilliseconds 
                                        < config.AlertCooldownMs)
                                {
                                    Console.WriteLine($"  → Alert cooldown active, suppressed.");
                                }
                                else
                                {
                                    // ─── ✓ TRIGGER ALERT ───
                                    Console.WriteLine($"  ★ ALERT TRIGGERED: {result.EventType} " +
                                        $"on Camera {cameraId} (confidence: {result.Confidence:P0})");

                                    TriggerAlert(result);
                                    lastAlertTime[result.EventType] = DateTime.Now;
                                }
                            }
                            else
                            {
                                Console.WriteLine($"  → Waiting for {config.RequiredConsecutiveFrames} " +
                                    $"consecutive detections...");
                            }
                        }
                    }

                    // Cycle frames
                    if (previousFrame != null) previousFrame.Dispose();
                    previousFrame = currentFrame;
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"[Camera {cameraId}] Error: {ex.Message}");
                }

                Thread.Sleep(30); // ~30fps
            }
        }

        // ─────────────────────────────────────────────────────
        // Event classification
        // ─────────────────────────────────────────────────────

        /// <summary>
        /// Classify the event type from a pair of frames.
        /// 
        /// In the real system, this uses:
        ///   - RF (Random Forest) classifier
        ///   - LR (Logistic Regression) classifier
        ///   - NB (Naive Bayes) classifier
        ///   - HMM (Hidden Markov Model) for sequence events
        ///   - MIM (Motion Influence Map) for spatial events
        ///
        /// The classifiers are binary (normal/abnormal), so event type is
        /// inferred from the detection path that triggered and which event
        /// categories are enabled.
        /// </summary>
        static DetectionResult ClassifyFrame(
            Mat currentFrame, Mat previousFrame, int cameraId, DetectionConfig config)
        {
            var result = new DetectionResult
            {
                CameraId = cameraId,
                Timestamp = DateTime.Now,
                EventType = "Normal",
                Confidence = 1.0
            };

            if (previousFrame == null || previousFrame.IsEmpty)
                return result;

            // ── Extract optical flow features ──
            double[] features = ExtractOpticalFlowFeatures(currentFrame, previousFrame);
            double meanX = features[0];
            double meanY = features[1];

            // ── Compute motion magnitude ──
            double motionMag = Math.Sqrt(meanX * meanX + meanY * meanY);

            // Filter out trivial motion (noise)
            if (motionMag < config.MinMotionMagnitude)
            {
                result.EventType = "Normal";
                result.Confidence = 1.0;
                return result;
            }

            // ── Run classifiers (pseudocode — replace with your actual models) ──
            // int RF_answer  = RF.Decide(features);    // 0=normal, 1=abnormal
            // bool LR_answer = LR.Decide(features);    // false=normal, true=abnormal
            // int NB_answer  = NB.Decide(intFeatures);  // 0=normal, 1=abnormal
            // double hmmLog  = HMM.LogLikelihood(intFeatures);

            // For this example, simulate classification:
            double abnormalVote = 0, normalVote = 0;
            bool simulatedRF = motionMag > 200;
            bool simulatedLR = motionMag > 180;
            bool simulatedNB = motionMag > 150;

            if (simulatedRF)  abnormalVote += 0.978; else normalVote += 0.978;
            if (simulatedLR)  abnormalVote += 0.843; else normalVote += 0.843;
            if (simulatedNB)  abnormalVote += 0.875; else normalVote += 0.875;

            double totalVote = abnormalVote + normalVote;
            double confidence = totalVote > 0 ? abnormalVote / totalVote : 0;

            // ── Classify event type based on signal characteristics ──
            if (confidence > 0.5 && abnormalVote > normalVote)
            {
                // High confidence abnormal — likely violence
                result.EventType = "Violence";
                result.Confidence = confidence;
            }
            else if (motionMag > 600)
            {
                // Very high motion — likely camera covering
                result.EventType = "Covering camera";
                result.Confidence = Math.Min(1.0, motionMag / 900.0);
            }
            else if (motionMag > 380)
            {
                // High motion — likely running
                result.EventType = "Running";
                result.Confidence = Math.Min(1.0, motionMag / 570.0);
            }
            else if (motionMag > 50)
            {
                // Moderate motion
                result.EventType = "Motion";
                result.Confidence = Math.Min(1.0, motionMag / 150.0);
            }
            else
            {
                result.EventType = "Normal";
                result.Confidence = 1.0;
            }

            return result;
        }

        /// <summary>
        /// Extract optical flow features from two frames.
        /// Returns [mean_X, mean_Y] of shifted feature points.
        /// </summary>
        static double[] ExtractOpticalFlowFeatures(Mat currentFrame, Mat previousFrame)
        {
            try
            {
                Image<Gray, byte> prevGrey = previousFrame.ToImage<Gray, byte>();
                Image<Gray, byte> currGrey = currentFrame.ToImage<Gray, byte>();

                // Compute dense optical flow
                Image<Gray, float> flowX = new Image<Gray, float>(currGrey.Width, currGrey.Height);
                Image<Gray, float> flowY = new Image<Gray, float>(currGrey.Width, currGrey.Height);

                CvInvoke.CalcOpticalFlowFarneback(
                    prevGrey, currGrey, flowX, flowY,
                    0.5, 3, 15, 3, 6, 1.3, 0);

                // Compute magnitude
                Mat mag = new Mat(), ang = new Mat();
                CvInvoke.CartToPolar(flowX, flowY, mag, ang);

                // Compute mean magnitude
                var meanVal = CvInvoke.Mean(mag);

                prevGrey.Dispose();
                currGrey.Dispose();
                flowX.Dispose();
                flowY.Dispose();
                mag.Dispose();
                ang.Dispose();

                return new double[] { meanVal.V0 * 100, meanVal.V0 * 100 };
            }
            catch (Exception)
            {
                return new double[] { 0.0, 0.0 };
            }
        }

        // ─────────────────────────────────────────────────────
        // Multi-frame validation helpers
        // ─────────────────────────────────────────────────────

        static void RecordEvent(Queue<string> history, string eventType, int maxSize)
        {
            history.Enqueue(eventType);
            while (history.Count > maxSize + 2)
                history.Dequeue();
        }

        static bool HasConsecutiveAgreement(
            Queue<string> history, string eventType, int required)
        {
            if (history.Count < required) return false;

            int matchCount = 0;
            foreach (var evt in history.Reverse())
            {
                if (evt == eventType)
                {
                    matchCount++;
                    if (matchCount >= required) return true;
                }
                else break;
            }
            return false;
        }

        // ─────────────────────────────────────────────────────
        // Alert handling
        // ─────────────────────────────────────────────────────

        static void TriggerAlert(DetectionResult result)
        {
            // In a real system, this would:
            //   - Play alarm sound
            //   - Save snapshot
            //   - Update UI warning indicator
            //   - Log to database
            //   - Send notification
            Console.WriteLine($"  [ALERT] Camera {result.CameraId}: {result.EventType} " +
                $"at {result.Timestamp:HH:mm:ss} (confidence: {result.Confidence:P0})");
        }
    }
}

// ============================================================================
// SUGGESTED IMPROVEMENTS (already implemented in EventClassifier.cs):
//
// 1. CONFIDENCE THRESHOLD
//    - Only trigger alert when confidence exceeds a minimum value (default 0.6)
//    - Prevents false alerts from ambiguous detections
//    - Tunable per deployment via EventClassifier.ConfidenceThreshold
//
// 2. MULTI-FRAME VALIDATION
//    - Require N consecutive frames (default 3) to agree on the same event type
//    - Prevents single-frame noise from triggering alerts
//    - A momentary glitch won't trigger a false alarm
//    - Tunable via EventClassifier.RequiredConsecutiveFrames
//
// 3. SMALL MOTION FILTERING
//    - Ignore motion below a minimum magnitude threshold (default 50.0)
//    - Filters out camera sensor noise, minor lighting changes, and trivial motion
//    - Tunable via EventClassifier.MinMotionMagnitude
//
// 4. ALERT COOLDOWN
//    - Prevent repeated alerts for the same event within a cooldown period
//    - Default 3 seconds between motion alerts
//    - Prevents alert fatigue
//
// 5. EVENT TYPE CLASSIFICATION BEFORE ALERT
//    - The system now classifies WHAT type of event occurred before deciding
//      whether to trigger an alert
//    - Only events matching the allowed abnormal types will trigger alerts
//    - Normal activity (walking, sitting, talking) will NOT trigger alerts
// ============================================================================
