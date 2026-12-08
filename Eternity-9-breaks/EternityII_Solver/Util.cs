using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;

namespace EternityII_Solver
{
    public static class Util
    {
        // 2026-09-03: console output previously had no wall-clock timestamps, only relative
        // "elapsed" counters, making it hard to tell when a line was written across restarts and
        // multi-day runs. All logging goes through this so every line gets one consistently.
        public static void Log(string format, params object[] args)
        {
            string message = args != null && args.Length > 0 ? string.Format(format, args) : format;
            Console.WriteLine("[{0:yyyy-MM-dd HH:mm:ss}] {1}", DateTime.Now, message);
        }

        public static readonly List<int> side_edges = new List<int>() { 1, 5, 9, 13, 17 };
        public static readonly List<int> middle_edges = new List<int>() { 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 21, 22 };
        public static List<int> heuristic_sides = new List<int>() { 13, 16, 10 }; // There is a lot of overlap between these sides

        // 2026-08-16 break-tuning harness: overridable via ETERNITY_BREAK_INDEXES
        // (comma-separated ints) so a leave-one-out sweep can run many configs
        // without recompiling.
        //
        // 2026-08-19: default changed from Blackwood's published 10-entry schedule to the 9-entry
        // one with 239 dropped -- this used to be opt-in only (a process had to be launched with
        // the env var explicitly set), which is exactly the kind of setting that silently reverts
        // on the next restart if nobody remembers to set it again. It's now the baked-in default,
        // matching BwUtil.BREAK_INDEXES_ALLOWED on the Java/GPU side, since this schedule (not the
        // original 10-break one) is what actually produced the 12-13 conflict boards. Still
        // overridable via ETERNITY_BREAK_INDEXES for tuning sweeps.
        private static List<int> break_indexes_allowed = Load_Break_Indexes_Allowed();

        // 2026-09-17: ported from the Java/GPU solvers' DOUBLE_BREAK_ENABLED experiment, already
        // validated there (beats or ties single-break on every depth statistic and on final
        // HoleSolver conflict count, over paired same-seed trials). Allows ONE hardcoded step to
        // accept a candidate that needs BOTH sides broken at once, instead of the normal max of
        // one -- motivated by a REPLAY finding that breaking past a plateau needed a double break
        // at ONE cell, not two single breaks at different cells. Same step (239, the last entry of
        // the general break schedule above) as the Java ports, for direct comparability.
        public static readonly bool DOUBLE_BREAK_ENABLED =
            "true".Equals(Environment.GetEnvironmentVariable("ETERNITY_DOUBLE_BREAK"), StringComparison.OrdinalIgnoreCase);
        public const int DOUBLE_BREAK_STEP = 239;

        // 2026-09-02 experiment, extended 2026-09-04 to all four non-center hints: grants each
        // hint's candidate table (built with allowBreaks=true, see Program.cs) exactly one break
        // of budget, so if the (west,south) colours the search happens to produce at its cell
        // don't exactly match what the pinned piece needs, the branch can fall back to a one-side
        // match instead of dead-ending with zero fallback.
        //
        // CORRECTION 2026-09-04, then extension same day: the original {34, 45} was believed
        // (wrongly) to be hint208/hint255's own fill-steps. Verified against the live
        // master_piece_lookup that 34 and 45 are actually hint181's and hint249's own steps,
        // while hint208 sits at 188 and hint255 at 247 -- and those two were hard, zero-tolerance
        // pins the whole time this list existed, very likely the real cause of the population
        // bottlenecking hard at step 34 (the first of the four in fill order, with no fallback at
        // all). Rather than just fix the comment, extended the mechanism itself: hint181 and
        // hint249 now also get allowBreaks=true, with 188 and 247 added here so each of the four
        // hints unlocks its OWN +1 of budget exactly at its own step.
        //
        // This isn't cosmetic -- Get_Break_Array() is cumulative and GLOBAL (see the
        // breaks_this_turn check in the search loop: break_array[solve_index] -
        // cumulative_breaks[solve_index - 1]), so every break-tolerant hint draws from the SAME
        // pool, in fill order. With only {34, 45} unlocked, giving hint181/hint249
        // break-tolerance too would let them exhaust that 2-slot pool before hint208 (188) and
        // hint255 (247) ever get a turn, silently starving the two hints this mechanism was
        // originally built for. Adding 188 and 247 as their own unlock points guarantees each
        // hint has its own +1 available at its own step regardless of what any earlier hint
        // spent -- worst case (all four need a break) still resolves, since the pool has grown to
        // 4 by the time the last hint (255) is reached. See BwUtil.HINT_BREAK_INDEXES in the Java
        // ports for the same fix.
        //
        // Deliberately kept OUT of break_indexes_allowed/ETERNITY_BREAK_INDEXES: that list also
        // drives First_Break_Index(), which every ordinary (non-hint) cell uses to decide
        // middles_no_break vs middles_with_break. Folding these in would have dropped that
        // cutoff from 201 to 34, silently making ~150+ unrelated cells break-tolerant too. This
        // list feeds ONLY Get_Break_Array()'s cumulative budget, never First_Break_Index().
        private static readonly List<int> hint_break_indexes = new List<int>() { 34, 45, 188, 247 };

        private static List<int> Load_Break_Indexes_Allowed()
        {
            string env = Environment.GetEnvironmentVariable("ETERNITY_BREAK_INDEXES");
            if (string.IsNullOrWhiteSpace(env))
                // Blackwood's original 10-entry schedule. 239 was dropped 2026-08-24 on the theory
                // that allowing 10 breaks capped the best possible result at 470, and restored
                // 2026-08-30 because that was wrong: the schedule is a per-depth CEILING, not a
                // quota, and Get_Rotated_Pieces scores breaks at -100000 each so the search takes
                // one only when stuck. A 10-break-allowed run finishing on 9 breaks is a 471.
                // See BwUtil.BREAK_INDEXES_ALLOWED in the Java ports for the full write-up.
                // (The containing folder is still named Eternity-9-breaks for path stability.)
                return new List<int>() { 201, 206, 211, 216, 221, 225, 229, 233, 237, 239 };

            return env.Split(',').Select(s => int.Parse(s.Trim())).ToList();
        }

        public static ushort Calculate_Two_Sides(ushort side1, ushort side2)
        {
            return (ushort)(((side1) * 23) + (side2));
        }

        public static List<RotatedPieceWithLeftBottom> Get_Rotated_Pieces(Piece piece, bool allowbreaks = false)
        {
            int score = 0;

            byte heuristic_side_count = 0;
            foreach (var side in heuristic_sides)
            {
                if (piece.LeftSide == side)
                {
                    score += 100;
                    heuristic_side_count++;
                }
                if (piece.TopSide == side)
                {
                    score += 100;
                    heuristic_side_count++;
                }
                if (piece.RightSide == side)
                {
                    score += 100;
                    heuristic_side_count++;
                }
                if (piece.BottomSide == side)
                {
                    score += 100;
                    heuristic_side_count++;
                }
            }

            List<RotatedPieceWithLeftBottom> rotatedPieces = new List<RotatedPieceWithLeftBottom>();
            for (ushort left = 0; left <= 22; left++)
            {
                for (ushort bottom = 0; bottom <= 22; bottom++)
                {
                    byte rotations_breaks_0 = 0;
                    byte side_breaks_0 = 0;
                    if (piece.LeftSide != left)
                    {
                        rotations_breaks_0++;

                        if (side_edges.Contains(piece.LeftSide))
                        {
                            side_breaks_0++;
                        }
                    }
                    if (piece.BottomSide != bottom)
                    {
                        rotations_breaks_0++;

                        if (side_edges.Contains(piece.BottomSide))
                        {
                            side_breaks_0++;
                        }
                    }

                    if ((rotations_breaks_0 == 0) ||
                        ((rotations_breaks_0 == 1) && (allowbreaks)) ||
                        ((rotations_breaks_0 == 2) && (allowbreaks) && (DOUBLE_BREAK_ENABLED)))
                    {
                        if (side_breaks_0 == 0)
                        {
                            rotatedPieces.Add(new RotatedPieceWithLeftBottom()
                            {
                                LeftBottom = Calculate_Two_Sides(left, bottom),
                                RotatedPiece = new RotatedPiece()
                                {
                                    PieceNumber = piece.PieceNumber,
                                    Rotations = 0,
                                    TopSide = piece.TopSide,
                                    RightSide = piece.RightSide,
                                    Break_Count = rotations_breaks_0,
                                    Heuristic_Side_Count = heuristic_side_count
                                },
                                Score = (score - 100000 * rotations_breaks_0)
                            });
                        }
                    }

                    byte rotations_breaks_1 = 0;
                    byte side_breaks_1 = 0;
                    if (piece.BottomSide != left)
                    {
                        rotations_breaks_1++;
                        if (side_edges.Contains(piece.BottomSide))
                        {
                            side_breaks_1++;
                        }
                    }
                    if (piece.RightSide != bottom)
                    {
                        rotations_breaks_1++;
                        if (side_edges.Contains(piece.RightSide))
                        {
                            side_breaks_1++;
                        }
                    }

                    if ((rotations_breaks_1 == 0) ||
                        ((rotations_breaks_1 == 1) && (allowbreaks)) ||
                        ((rotations_breaks_1 == 2) && (allowbreaks) && (DOUBLE_BREAK_ENABLED)))
                    {
                        if (side_breaks_1 == 0)
                        {
                            rotatedPieces.Add(new RotatedPieceWithLeftBottom()
                            {
                                LeftBottom = Calculate_Two_Sides(left, bottom),
                                RotatedPiece = new RotatedPiece()
                                {
                                    PieceNumber = piece.PieceNumber,
                                    Rotations = 1,
                                    TopSide = piece.LeftSide,
                                    RightSide = piece.TopSide,
                                    Break_Count = rotations_breaks_1,
                                    Heuristic_Side_Count = heuristic_side_count
                                },
                                Score = (score - 100000 * rotations_breaks_1)
                            });
                        }
                    }

                    byte rotations_breaks_2 = 0;
                    byte side_breaks_2 = 0;
                    if (piece.RightSide != left)
                    {
                        rotations_breaks_2++;

                        if (side_edges.Contains(piece.RightSide))
                        {
                            side_breaks_2++;
                        }
                    }
                    if (piece.TopSide != bottom)
                    {
                        rotations_breaks_2++;

                        if (side_edges.Contains(piece.TopSide))
                        {
                            side_breaks_2++;
                        }
                    }

                    if ((rotations_breaks_2 == 0) ||
                        ((rotations_breaks_2 == 1) && (allowbreaks)) ||
                        ((rotations_breaks_2 == 2) && (allowbreaks) && (DOUBLE_BREAK_ENABLED)))
                    {
                        if (side_breaks_2 == 0)
                        {
                            rotatedPieces.Add(new RotatedPieceWithLeftBottom()
                            {
                                LeftBottom = Calculate_Two_Sides(left, bottom),
                                RotatedPiece = new RotatedPiece()
                                {
                                    PieceNumber = piece.PieceNumber,
                                    Rotations = 2,
                                    TopSide = piece.BottomSide,
                                    RightSide = piece.LeftSide,
                                    Break_Count = rotations_breaks_2,
                                    Heuristic_Side_Count = heuristic_side_count
                                },
                                Score = (score - 100000 * rotations_breaks_2)
                            });
                        }
                    }

                    byte rotations_breaks_3 = 0;
                    byte side_breaks_3 = 0;
                    if (piece.TopSide != left)
                    {
                        rotations_breaks_3++;

                        if (side_edges.Contains(piece.TopSide))
                        {
                            side_breaks_3++;
                        }
                    }
                    if (piece.LeftSide != bottom)
                    {
                        rotations_breaks_3++;

                        if (side_edges.Contains(piece.LeftSide))
                        {
                            side_breaks_3++;
                        }
                    }

                    if ((rotations_breaks_3 == 0) ||
                        ((rotations_breaks_3 == 1) && (allowbreaks)) ||
                        ((rotations_breaks_3 == 2) && (allowbreaks) && (DOUBLE_BREAK_ENABLED)))
                    {
                        if (side_breaks_3 == 0)
                        {
                            rotatedPieces.Add(new RotatedPieceWithLeftBottom()
                            {
                                LeftBottom = Calculate_Two_Sides(left, bottom),
                                RotatedPiece = new RotatedPiece()
                                {
                                    PieceNumber = piece.PieceNumber,
                                    Rotations = 3,
                                    TopSide = piece.RightSide,
                                    RightSide = piece.BottomSide,
                                    Break_Count = rotations_breaks_3,
                                    Heuristic_Side_Count = heuristic_side_count
                                },
                                Score = (score - 100000 * rotations_breaks_3)
                            });
                        }
                    }
                }
            }

            return rotatedPieces;
        }

        public static void Save_Board(RotatedPiece[] board, ushort maxSolveIndex)
        {
            var board_pieces = Get_Pieces();

            StringBuilder entire_board = new StringBuilder();
            StringBuilder url = new StringBuilder();

            for (int i = 15; i >= 0; i--)
            {
                StringBuilder row = new StringBuilder();

                for (int j = 0; j < 16; j++)
                {
                    if (board[i * 16 + j].PieceNumber > 0)
                    {
                        row.Append(string.Format("{0}/{1} ", (((int)board[i * 16 + j].PieceNumber)).ToString().PadLeft(3, ' '), board[i * 16 + j].Rotations));
                        Piece p = new Piece();

                        foreach (var k in board_pieces)
                            if (k.PieceNumber == board[i * 16 + j].PieceNumber) { p = k; break; }

                        if (board[i * 16 + j].Rotations == 0)
                        {
                            url.Append((char)(p.TopSide + 'a'));
                            url.Append((char)(p.RightSide + 'a'));
                            url.Append((char)(p.BottomSide + 'a'));
                            url.Append((char)(p.LeftSide + 'a'));
                        }
                        if (board[i * 16 + j].Rotations == 1)
                        {
                            url.Append((char)(p.LeftSide + 'a'));
                            url.Append((char)(p.TopSide + 'a'));
                            url.Append((char)(p.RightSide + 'a'));
                            url.Append((char)(p.BottomSide + 'a'));
                        }
                        if (board[i * 16 + j].Rotations == 2)
                        {
                            url.Append((char)(p.BottomSide + 'a'));
                            url.Append((char)(p.LeftSide + 'a'));
                            url.Append((char)(p.TopSide + 'a'));
                            url.Append((char)(p.RightSide + 'a'));
                        }
                        if (board[i * 16 + j].Rotations == 3)
                        {
                            url.Append((char)(p.RightSide + 'a'));
                            url.Append((char)(p.BottomSide + 'a'));
                            url.Append((char)(p.LeftSide + 'a'));
                            url.Append((char)(p.TopSide + 'a'));
                        }
                    }
                    else
                    {
                        row.Append("---/- ");
                        url.Append("aaaa");
                    }
                }

                entire_board.AppendLine(row.ToString());
            }

            string link = "https://e2.bucas.name/#puzzle=Joshua_Blackwood&board_w=16&board_h=16&board_edges=" + url + "&motifs_order=jblackwood";
            string board_string = entire_board.ToString();
            board_string += "\n";
            board_string += link;

            Guid? g = null;

            using (MD5 md5 = MD5.Create())
            {
                byte[] hash = md5.ComputeHash(Encoding.Default.GetBytes(board_string));
                g = new Guid(hash);
            }

            Random rand = new Random();
            string filename = maxSolveIndex.ToString() + "_" + g.Value.ToString() + "_" + rand.Next(0, 1000000).ToString() + ".txt";
            // NOT MyDocuments. On this machine Documents is OneDrive-redirected
            // by Known Folder Move, so every board written here was uploaded to
            // the cloud: 389,856 files / ~1 GB by 2026-08-13, which filled the
            // quota and made OneDrive prompt repeatedly about mass deletions.
            // Board files are bulk intermediate output -- there is no reason to
            // sync them anywhere.
            //
            // UserProfile is never touched by Known Folder Move, so this stays
            // local. Override with ETERNITY_SOLUTIONS_DIR if the boards should
            // live elsewhere (a different drive, for instance).
            string path = Environment.GetEnvironmentVariable("ETERNITY_SOLUTIONS_DIR");
            if (string.IsNullOrWhiteSpace(path))
            {
                path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "EternitySolutions_CSharpCPU");
            }
            Directory.CreateDirectory(path);
            System.IO.File.WriteAllText(Path.Combine(path, filename), board_string);

            // 2026-08-16: every one of the 14,850 files this folder held before
            // today was labelled ONLY by depth, never by conflict count -- nobody
            // had actually looked at what any of them completed to, which is
            // exactly how a genuinely good result could sit here unnoticed. Label
            // going forward instead of letting that pile back up: reuse the
            // existing, already-tested dk.puzzle.tools.HoleSolver CLI (same tool
            // used all day for this) rather than reimplementing hole-filling here.
            // Wrapped so ANY failure here (java missing, timeout, bad classpath)
            // can never affect the actual search -- this only runs after the raw
            // save has already succeeded.
            TryLabelWithConflictCount(link, maxSolveIndex, path, Path.Combine(path, filename));
        }

        // Guards everything from HoleSolver's own output discovery through the prune below (the Drive upload
        // itself runs after the lock is released, see TryLabelWithConflictCount).
        // All workers (10 per arm, two arms) share eternityRoot (where HoleSolver writes its Errors*_Base<depth>_*
        // output, matched only by depth+recency, not a unique id) and saveDir (prune + upload-check) -- with no
        // lock, two workers completing at the same depth within the same second raced on each other's
        // files ("being used by another process" / "could not find file" / "access denied", 246 times
        // over the first 5.5 days of this run, silently skipping the upload for every affected board).
        // Cheap to serialize only because attempts are long: every attempt makes about 4.3 labelled saves at
        // depth>=246 and lasts about 25 minutes. Lowering the save depth would make this section the bottleneck.
        //
        // 2026-09-30: the solver now runs as TWO processes (a P-core arm and an E-core arm, 10 workers each)
        // that share eternityRoot, saveDir and csharp_completed_links.log, so this in-process lock is
        // paired with a named cross-process mutex (below), held for the same span.
        private static readonly object LabelAndUploadLock = new object();

        // 2026-12-08: a worker saves at every new deepest point >= 246, so going 248 -> 249 -> 250 gives one HoleSolver completion per
        // depth, and when the extra piece is the one HoleSolver had put there anyway the completed board is the SAME board again
        // (saved 2-4 times, ~10 s apart, consecutive Base numbers). The SHA-256 of each completed link kept by this process, so a
        // repeat is dropped instead of saved, logged and uploaded again. Only read and written under LabelAndUploadLock.
        private static readonly HashSet<string> keptCompletedBoards = new HashSet<string>(StringComparer.Ordinal);

        // How long a worker waits for the mutex before giving up on it. A legitimate wait is the other arm's workers
        // queueing one HoleSolver run (at most 60 s) at a time; a holder that is alive but frozen from outside
        // (debugger, WER dump, suspended process) would otherwise block every worker that reaches depth>=246 for good,
        // with nothing in the log. ETERNITY_LABEL_LOCK_TIMEOUT_SECONDS overrides the 10 minutes (used by the tests).
        private static readonly TimeSpan CrossProcessLockTimeout = TimeSpan.FromSeconds(ReadLockTimeoutSeconds());

        private static int ReadLockTimeoutSeconds()
        {
            int seconds;
            return int.TryParse(Environment.GetEnvironmentVariable("ETERNITY_LABEL_LOCK_TIMEOUT_SECONDS"), out seconds) && seconds > 0 ? seconds : 600;
        }

        // Created on first use inside EnterCrossProcessLock, never in a static initializer: a failure there
        // would poison this whole static class (every Log call included) instead of just this lock.
        private static System.Threading.Mutex crossProcessLock;
        private static bool crossProcessLockUnavailable;

        // Called with LabelAndUploadLock already held, so only one thread per process gets here at a time
        // (that also makes the lazy creation safe). Returns true when the mutex is held by this thread.
        private static bool EnterCrossProcessLock()
        {
            try
            {
                if (crossProcessLockUnavailable) return false;
                if (crossProcessLock == null)
                    crossProcessLock = new System.Threading.Mutex(false, @"Local\EternityII_Solver_LabelAndUpload");
                if (!crossProcessLock.WaitOne(CrossProcessLockTimeout))
                {
                    Log("WARNING: gave up after {0:N0} s waiting for the label/upload lock held by the other solver process; carrying on with the in-process lock only.", CrossProcessLockTimeout.TotalSeconds);
                    return false;
                }
                return true;
            }
            catch (System.Threading.AbandonedMutexException)
            {
                // The other solver process was ended (e.g. a restart) while one of its workers held the mutex.
                // Windows hands the mutex to us anyway; the shared folders are consistent enough to carry on
                // (worst case one half-labelled board, which the next prune or upload check cleans up).
                Log("WARNING: the other solver process ended while holding the label/upload lock (a restart?); taking it over.");
                return true;
            }
            catch (Exception e)
            {
                crossProcessLockUnavailable = true;
                Log("WARNING: cross-process label/upload lock unavailable ({0}); using the in-process lock only.", e.Message);
                return false;
            }
        }

        private static void ExitCrossProcessLock()
        {
            try { crossProcessLock.ReleaseMutex(); } catch (Exception) { }
        }

        private static void TryLabelWithConflictCount(string link, ushort maxSolveIndex, string saveDir, string baseboardFilePath)
        {
            const string eternityRoot = @"C:\Users\knuda\IdeaProjects\Eternity";
            // Filled in under the lock, used after it is released: the Drive upload (with its retries) needs only these
            // three values, so a slow or retried upload no longer holds up the other workers of both arms.
            string uploadPrefix = null, uploadLink = null;
            int uploadConflicts = 0;
            try
            {
                lock (LabelAndUploadLock)
                {
                bool crossProcessHeld = EnterCrossProcessLock();
                try
                {
                // HoleSolver loads pieces.csv via a bare relative FileReader("pieces.csv")
                // -- confirmed 2026-08-16 by reading Eternity.loadPieces() directly, after
                // an earlier version of this method set WorkingDirectory to saveDir and
                // it silently fell back to "mock data" (logged at INFO, not thrown) rather
                // than failing loudly. So this MUST run from eternityRoot for real piece
                // data, and its own ErrorsNN_... output (also written relative to CWD)
                // has to be moved into saveDir afterward instead of landing there directly.
                const string javaExe = @"C:\Users\knuda\.jdks\ms-21.0.10\bin\java.exe";
                string classpath = eternityRoot + @"\target\classes;" +
                    System.IO.File.ReadAllText(Path.Combine(eternityRoot, "cp.txt")).Trim();

                // UTC on both sides of the file-time comparison below: local times repeat for an hour when the clocks go
                // back (03:00 -> 02:00 on Sunday 2026-10-25), and a labelling call in flight at that moment found no files.
                DateTime launchTimeUtc = DateTime.UtcNow;

                var psi = new ProcessStartInfo
                {
                    FileName = javaExe,
                    WorkingDirectory = eternityRoot,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true,
                };
                psi.ArgumentList.Add("-cp");
                psi.ArgumentList.Add(classpath);
                psi.ArgumentList.Add("dk.puzzle.tools.HoleSolver");
                psi.ArgumentList.Add(link);
                psi.ArgumentList.Add("5000");
                psi.ArgumentList.Add(maxSolveIndex.ToString()); // baseLabel -> "BaseNNN" in the output filename

                var stdout = new StringBuilder();
                var stderr = new StringBuilder();
                int exitCode;
                using (var proc = Process.Start(psi))
                {
                    // Read async while waiting -- HoleSolver's own verbose per-region
                    // output can fill the OS pipe buffer and deadlock this process
                    // against WaitForExit if nothing drains it, which is the likely
                    // real cause of the timeout warning below firing even on boards
                    // that otherwise complete in seconds.
                    proc.OutputDataReceived += (s, e) => { if (e.Data != null) stdout.AppendLine(e.Data); };
                    // stderr used to be thrown away; it is the only place a bad classpath, a wrong JDK path or a Java
                    // exception shows up (kept to the first ~4 KB, enough to say what happened)
                    proc.ErrorDataReceived += (s, e) => { if (e.Data != null && stderr.Length < 4000) stderr.AppendLine(e.Data); };
                    proc.BeginOutputReadLine();
                    proc.BeginErrorReadLine();

                    if (!proc.WaitForExit(60000))
                    {
                        proc.Kill(entireProcessTree: true);
                        Log("WARNING: HoleSolver labelling timed out for depth {0}, raw save kept unlabelled.", maxSolveIndex);
                        return;
                    }
                    proc.WaitForExit(); // lets the async readers deliver their last lines before stdout is parsed
                    exitCode = proc.ExitCode;
                }

                // Move the two files this specific invocation just wrote (matched by the
                // baseLabel we passed in, plus a LastWriteTime after we launched -- narrow
                // enough that unrelated pre-existing Errors*_Base<depth>_* files, if any,
                // are never touched) from the project root into saveDir.
                string pattern = "Errors*_Base" + maxSolveIndex + "_*";
                var newFiles = Directory.GetFiles(eternityRoot, pattern)
                    .Where(f => System.IO.File.GetLastWriteTimeUtc(f) >= launchTimeUtc.AddSeconds(-1))
                    .ToList();
                foreach (string f in newFiles)
                {
                    string dest = Path.Combine(saveDir, Path.GetFileName(f));
                    System.IO.File.Move(f, dest, overwrite: true);
                }

                // HoleSolver prints the COMPLETED (hole-filled) board's link -- the one
                // actually worth having, unlike the partial-board link this method was
                // handed as a parameter -- after this exact marker. Relay it into
                // whatever this process's own stdout is redirected to, so a good result
                // shows up right in the run log instead of requiring an offline
                // reconstruction pass over the saved grid file later.
                const string marker = "=== Final result (use this link) ===";
                string captured = stdout.ToString();
                int markerIdx = captured.IndexOf(marker, StringComparison.Ordinal);
                string labelledName = newFiles.Select(Path.GetFileName).FirstOrDefault(n => n.Contains("_RawBoard.txt"));
                string completedLink = null;
                // A failed labelling run used to leave no trace at all (a bad cp.txt or JDK path, a rebuilt target\classes,
                // an exception inside HoleSolver): the raw save just stayed unlabelled and the log showed no warning.
                if (exitCode != 0 || markerIdx < 0 || labelledName == null)
                    Log("WARNING: HoleSolver labelling for depth {0} did not complete cleanly (exit code {1}, final result printed: {2}, Errors*_RawBoard.txt written: {3}); raw save kept unlabelled. Output: {4}",
                        maxSolveIndex, exitCode, markerIdx >= 0 ? "yes" : "no", labelledName != null ? "yes" : "no", Brief(stderr.Length > 0 ? stderr.ToString() : captured));
                if (markerIdx >= 0)
                {
                    string afterMarker = captured.Substring(markerIdx + marker.Length).TrimStart('\r', '\n');
                    int lineEnd = afterMarker.IndexOfAny(new[] { '\r', '\n' });
                    completedLink = (lineEnd >= 0 ? afterMarker.Substring(0, lineEnd) : afterMarker).Trim();
                    if (completedLink.Length > 0 &&
                        !keptCompletedBoards.Add(Convert.ToHexString(SHA256.HashData(Encoding.ASCII.GetBytes(completedLink)))))
                    {
                        // The same completed board as one this arm already kept: remove the files this run just wrote and stop
                        // here, before the completed-links log, the pruning and the Drive upload.
                        foreach (string f in newFiles)
                        {
                            try { System.IO.File.Delete(Path.Combine(saveDir, Path.GetFileName(f))); } catch (Exception) { }
                        }
                        if (!string.IsNullOrEmpty(baseboardFilePath))
                        {
                            try { System.IO.File.Delete(baseboardFilePath); } catch (Exception) { }
                        }
                        Log("DUPLICATE {0}: the same completed board as one this arm saved earlier; not kept and not uploaded.", labelledName ?? ("depth" + maxSolveIndex));
                        return;
                    }
                    if (completedLink.Length > 0)
                    {
                        Log("COMPLETED_LINK {0}: {1}", labelledName ?? ("depth" + maxSolveIndex), completedLink);

                        // 2026-09-06: this solver had no persistent completed-links file at all --
                        // only whatever stdout redirect a launch happened to use that time, which
                        // has no stable name across restarts (csharp_stdout_246.log, then
                        // _fixed.log, ...). Matches the Java ports' gpu_completed_links.log: one
                        // small, append-only, ALWAYS-at-this-path file, so a link is always
                        // findable without checking Drive or guessing which redirect is current.
                        Match conflictMatch = labelledName != null ? Regex.Match(labelledName, @"^Errors(\d+)_") : Match.Empty;
                        int conflicts = conflictMatch.Success ? int.Parse(conflictMatch.Groups[1].Value) : -1;
                        AppendCompletedLink(labelledName ?? ("depth" + maxSolveIndex), conflicts, maxSolveIndex, completedLink, eternityRoot);
                    }
                }

                // Retention: keep only what's within 1 conflict of the best labelled
                // result currently on disk in this folder, delete the rest. Recomputed
                // from what's actually on disk every time (not tracked as running state)
                // so a later improvement retroactively cleans out now-stale near-misses
                // too, not just future saves -- the same policy manually applied to the
                // old 14,850-file EternitySolutions pile on 2026-08-16, just automatic
                // here so that pile never reaccumulates. Scoped strictly to saveDir and
                // to the exact naming this method itself produces.
                //
                // 2026-08-18: before pruning, rename the baseboard (still in Blackwood's own
                // numbering, unlike the RawBoard/physical_layout files -- see PruneAboveThreshold)
                // onto the same Errors{N}_Base{D}_{time} prefix as its siblings, as "..._baseboard.txt".
                // This is what makes it a directly usable GPU seed: BwSeedLoader needs a file in
                // Blackwood's own piece numbering, and until now the only one that existed got
                // deleted the moment it stopped being needed here.
                if (labelledName != null)
                {
                    string prefix = labelledName.Substring(0, labelledName.Length - "_RawBoard.txt".Length);
                    if (!string.IsNullOrEmpty(baseboardFilePath) && System.IO.File.Exists(baseboardFilePath))
                    {
                        string renamedBaseboard = Path.Combine(saveDir, prefix + "_baseboard.txt");
                        System.IO.File.Move(baseboardFilePath, renamedBaseboard, overwrite: true);
                    }
                    PruneAboveThreshold(saveDir);

                    // PruneAboveThreshold may have just deleted THIS board (if it wasn't within 1 of
                    // the best on disk) -- checking survival here instead of recomputing the threshold
                    // ourselves means this can never drift out of sync with what pruning actually decided.
                    Match conflictMatch = Regex.Match(prefix, @"^Errors(\d+)_");
                    if (conflictMatch.Success && !string.IsNullOrEmpty(completedLink) &&
                        System.IO.File.Exists(Path.Combine(saveDir, prefix + "_RawBoard.txt")))
                    {
                        // uploaded after the lock is released (see uploadPrefix at the top)
                        uploadPrefix = prefix;
                        uploadConflicts = int.Parse(conflictMatch.Groups[1].Value);
                        uploadLink = completedLink;
                    }
                }
                }
                finally
                {
                    if (crossProcessHeld) ExitCrossProcessLock();
                }
                }

                if (uploadPrefix != null) UploadRecordToDrive(uploadPrefix, uploadConflicts, uploadLink, "C#");
            }
            catch (Exception e)
            {
                Log("WARNING: HoleSolver labelling failed for depth {0}: {1}", maxSolveIndex, e.Message);
            }
        }

        /// <summary>
        /// Mirrors the GPU/Java engines' own uploadRecordToDrive -- shelled out to a small Java CLI
        /// (dk.puzzle.io.DriveUploadCli) rather than reimplemented here, since RecordManager's actual
        /// Drive upload logic (auth, folder lookup, multipart upload) only exists on the Java side.
        /// Same "never let this affect the save that already succeeded" wrapping as the HoleSolver call.
        /// 2026-10-16: the CLI exits 0 even when the upload failed (RecordManager.uploadToDrive swallows every exception and
        /// only prints ">>> [GOOGLE DRIVE FEJL]" to stderr), so a failed upload used to be invisible and was never retried
        /// (146 attempts against 145 successes in 15 days). Now stderr and the exit code are read, a failed attempt is
        /// retried (4 attempts, 10 / 30 / 60 s apart) and a final failure is logged as a WARNING.
        /// </summary>
        private static void UploadRecordToDrive(string prefix, int conflicts, string completedLink, string source)
        {
            const int attempts = 4;
            int[] pauseSeconds = { 10, 30, 60 };
            for (int attempt = 1; attempt <= attempts; attempt++)
            {
                string failure = TryUploadOnce(prefix, conflicts, completedLink, source);
                if (failure == null) return;
                Log("WARNING: Drive upload attempt {0} of {1} failed for {2}: {3}", attempt, attempts, prefix, failure);
                if (attempt < attempts) System.Threading.Thread.Sleep(pauseSeconds[attempt - 1] * 1000);
            }
            Log("WARNING: Drive upload GAVE UP for {0} ({1} conflicts) after {2} attempts; the board is still in the save folder and its link in csharp_completed_links.log.",
                prefix, conflicts, attempts);
        }

        /// <summary>One upload attempt. Returns null on success, otherwise a short description of what went wrong.</summary>
        private static string TryUploadOnce(string prefix, int conflicts, string completedLink, string source)
        {
            try
            {
                const string eternityRoot = @"C:\Users\knuda\IdeaProjects\Eternity";
                const string javaExe = @"C:\Users\knuda\.jdks\ms-21.0.10\bin\java.exe";
                string classpath = eternityRoot + @"\target\classes;" +
                    System.IO.File.ReadAllText(Path.Combine(eternityRoot, "cp.txt")).Trim();

                var psi = new ProcessStartInfo
                {
                    FileName = javaExe,
                    WorkingDirectory = eternityRoot,
                    UseShellExecute = false,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    CreateNoWindow = true,
                };
                psi.ArgumentList.Add("-cp");
                psi.ArgumentList.Add(classpath);
                psi.ArgumentList.Add("dk.puzzle.io.DriveUploadCli");
                psi.ArgumentList.Add(prefix);
                psi.ArgumentList.Add(conflicts.ToString());
                psi.ArgumentList.Add(source);
                psi.ArgumentList.Add(completedLink);

                var stderr = new StringBuilder();
                using (var proc = Process.Start(psi))
                {
                    proc.OutputDataReceived += (s, e) => { }; // drained so a chatty child cannot fill the pipe; not needed
                    proc.ErrorDataReceived += (s, e) => { if (e.Data != null && stderr.Length < 4000) stderr.AppendLine(e.Data); };
                    proc.BeginOutputReadLine();
                    proc.BeginErrorReadLine();

                    if (!proc.WaitForExit(60000))
                    {
                        proc.Kill(entireProcessTree: true);
                        return "timed out after 60 s";
                    }
                    proc.WaitForExit(); // lets the async readers deliver their last lines
                    string err = stderr.ToString();
                    if (proc.ExitCode != 0) return "exit code " + proc.ExitCode + ": " + Brief(err);
                    if (err.Contains("GOOGLE DRIVE FEJL")) return Brief(err);
                }
                return null;
            }
            catch (Exception e)
            {
                return e.Message;
            }
        }

        // One-line, length-limited rendering of a child process's output for a log line.
        private static string Brief(string text)
        {
            if (string.IsNullOrWhiteSpace(text)) return "(no output)";
            string oneLine = Regex.Replace(text.Trim(), @"\s*[\r\n]+\s*", " | ");
            return oneLine.Length <= 300 ? oneLine : oneLine.Substring(0, 300) + "...";
        }

        /// <summary>
        /// Appends one line to logs/csharp_completed_links.log, at a fixed path under eternityRoot
        /// regardless of how this run's own stdout happens to be redirected. Best-effort: a failure
        /// here must never affect the save that already succeeded. Same shape as the Java ports'
        /// appendCompletedLink (BlackwoodGpuRunner.java / BlackwoodSolver.java) -- timestamp,
        /// conflicts, depth, name, link -- though prefix here already carries the _RawBoard.txt
        /// suffix (matching this file's own COMPLETED_LINK convention), where Java's does not.
        /// </summary>
        private static void AppendCompletedLink(string prefix, int conflicts, int depth, string link, string eternityRoot)
        {
            try
            {
                string logDir = Path.Combine(eternityRoot, "logs");
                Directory.CreateDirectory(logDir);
                string logFile = Path.Combine(logDir, "csharp_completed_links.log");
                string timestamp = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss");
                string conflictsStr = conflicts >= 0 ? conflicts.ToString() : "?";
                string line = string.Format("{0}  conflicts={1,-3} depth={2,-3}  {3}  {4}\n",
                    timestamp, conflictsStr, depth, prefix, link);
                // Encoding.UTF8 writes a BOM on file creation; the Java ports' equivalent
                // (StandardCharsets.UTF_8) does not, so a plain UTF8Encoding(false) here keeps a
                // fresh copy of this file byte-identical in spirit -- no stray bytes before the
                // first timestamp for something that greps this file to line up with.
                System.IO.File.AppendAllText(logFile, line, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
            }
            catch (Exception e)
            {
                Log("WARNING: Could not append to csharp_completed_links.log: {0}", e.Message);
            }
        }

        private static void PruneAboveThreshold(string saveDir)
        {
            try
            {
                var conflictsByFile = new Dictionary<string, int>();
                foreach (string f in Directory.GetFiles(saveDir, "Errors*_RawBoard.txt"))
                {
                    var m = Regex.Match(Path.GetFileName(f), @"^Errors(\d+)_");
                    if (m.Success) conflictsByFile[f] = int.Parse(m.Groups[1].Value);
                }
                if (conflictsByFile.Count == 0) return;

                // Normally "within 1 of best-on-disk", which tightens forever as the record
                // improves -- fine near 471, but on the way there it means every future good
                // result stops being saved/uploaded/kept the moment anything ever beats it,
                // however far off that might be. This floor keeps results at or below it
                // permanently save-worthy regardless of how much better minOnDisk gets, so
                // results stay visible instead of thinning out over time. Mirror any change here
                // in the Java ports' alwaysSaveAtOrBelow() (BlackwoodGpuRunner.java,
                // BlackwoodSolver.java in both repos).
                //
                // 2026-09-06: default now depends on which regime is running -- 12 (468/480) was
                // the open/no-hints track's rare-good-result threshold; the five-clue regime's
                // equivalent is 18 (462/480), one better than the first genuinely clue-compliant
                // find (461/480) once the pin-rotation fix landed. An explicit ETERNITY_SAVE_FLOOR
                // still overrides either default.
                //
                // 2026-10-20: the no-hints floor is now 13 (467/480): with an 11 on disk the window
                // "within 1 of best" is 12, which would have deleted every 13.
                string saveFloorEnv = Environment.GetEnvironmentVariable("ETERNITY_SAVE_FLOOR");
                int saveFloor = string.IsNullOrWhiteSpace(saveFloorEnv)
                    ? (Program.non_center_hints_enabled ? 18 : 13)
                    : int.Parse(saveFloorEnv);
                int keepThreshold = Math.Max(saveFloor, conflictsByFile.Values.Min() + 1);

                // 2026-08-18: the baseboard is now a THIRD sibling (renamed onto the same prefix
                // right before this runs -- see the call site) instead of being deleted
                // unconditionally. It is Blackwood's own numbering, unlike RawBoard/physical_layout
                // (HoleSolver's internal numbering), which is what makes it usable as a GPU seed --
                // BwSeedLoader needs Blackwood-numbered files and previously had nothing this fresh
                // to read. Managing it here, under the same prefix-matched keep/delete rule as its
                // siblings, is what fixes the old "16 permanent orphans" problem: a baseboard whose
                // pair falls below a later-tightened threshold is deleted right along with it,
                // instead of being untouchable because nothing linked its GUID name back to a
                // conflict count.
                foreach (var kv in conflictsByFile)
                {
                    if (kv.Value <= keepThreshold) continue;
                    string rawBoardFile = kv.Key;
                    string prefix = rawBoardFile.Substring(0, rawBoardFile.Length - "_RawBoard.txt".Length);
                    string layoutFile = prefix + "_physical_layout.txt";
                    string baseboardFile = prefix + "_baseboard.txt";
                    System.IO.File.Delete(rawBoardFile);
                    if (System.IO.File.Exists(layoutFile)) System.IO.File.Delete(layoutFile);
                    if (System.IO.File.Exists(baseboardFile)) System.IO.File.Delete(baseboardFile);
                }
            }
            catch (Exception e)
            {
                Log("WARNING: retention cleanup failed: {0}", e.Message);
            }
        }

        public static int First_Break_Index()
        {
            if (break_indexes_allowed.Count == 0)
                return 256;

            return break_indexes_allowed.Min();
        }

        public static byte[] Get_Break_Array()
        {
            byte cumulativebreaksAllowed = 0;
            byte[] cumulativebreakArray = new byte[256];
            for (int i = 0; i < 256; i++)
            {
                // DOUBLE_BREAK_STEP (239) is already a member of break_indexes_allowed, so this
                // REPLACES its normal +1 with +2 at that one step rather than stacking on top of
                // it -- the search loop's own effective-cap fix (Program.cs) is what actually
                // restricts breakCount==2 candidates to this exact step; this just makes sure the
                // cumulative ceiling has the extra unit of budget available when it gets there.
                if (DOUBLE_BREAK_ENABLED && i == DOUBLE_BREAK_STEP)
                    cumulativebreaksAllowed += 2;
                // The hint grants are only meaningful when the hints are pinned. With hints off they
                // would pre-fund 4 extra breaks (ceiling 14 instead of 10), measured at ~+4 conflicts.
                else if (break_indexes_allowed.Contains(i) || (Program.non_center_hints_enabled && hint_break_indexes.Contains(i)))
                    cumulativebreaksAllowed++;

                cumulativebreakArray[i] = cumulativebreaksAllowed;
            }

            return cumulativebreakArray;
        }

        public static SearchIndex[] Get_Board_Order()
        {
            var board_order = new int[,] {
                    { 196,   197,    198,    199,    200,    205,    210,    215,    220,    225,    230,    235,    243,    249,    254,    255 },
                    { 191,  192,    193,    194,    195,    204,    209,    214,    219,    224,    229,    234,    242,    248,    252,    253 },
                    { 186,  187,    188,    189,    190,    203,    208,    213,    218,    223,    228,    233,    241,    247,    250,    251 },
                    { 181,  182,    183,    184,    185,    202,    207,    212,    217,    222,    227,    232,    240,    244,    245,    246 },
                    { 176,  177,    178,    179,    180,    201,    206,    211,    216,    221,    226,    231,    236,    237,    238,    239 },
                    { 160,  161,    162,    163,    164,    165,    166,    167,    168,    169,    170,    171,    172,    173,    174,    175 },
                    { 144,  145,    146,    147,    148,    149,    150,    151,    152,    153,    154,    155,    156,    157,    158,    159 },
                    { 128,  129,    130,    131,    132,    133,    134,    135,    136,    137,    138,    139,    140,    141,    142,    143 },
                    { 112,  113,    114,    115,    116,    117,    118,    119,    120,    121,    122,    123,    124,    125,    126,    127 },
                    { 96,   97,     98,     99,     100,    101,    102,    103,    104,    105,    106,    107,    108,    109,    110,    111 },
                    { 80,   81,     82,     83,     84,     85,     86,     87,     88,     89,     90,     91,     92,     93,     94,     95 },
                    { 64,   65,     66,     67,     68,     69,     70,     71,     72,     73,     74,     75,     76,     77,     78,     79 },
                    { 48,   49,     50,     51,     52,     53,     54,     55,     56,     57,     58,     59,     60,     61,     62,     63 },
                    { 32,   33,     34,     35,     36,     37,     38,     39,     40,     41,     42,     43,     44,     45,     46,     47 },
                    { 16,   17,     18,     19,     20,     21,     22,     23,     24,     25,     26,     27,     28,     29,     30,     31 },
                    { 0,    1,  2,  3,  4,  5,  6,  7,  8,  9,  10,     11,     12,     13,     14,     15 }
                };

            SearchIndex[] boardSearchSequence = new SearchIndex[256];
            for (byte row = 0; row < 16; row++)
            {
                for (byte col = 0; col < 16; col++)
                {
                    int pieceSequenceNumber = board_order[15 - row, col];
                    var searchIndex = new SearchIndex() { Row = row, Column = col };
                    boardSearchSequence[pieceSequenceNumber] = searchIndex;
                }
            }

            return boardSearchSequence;
        }

        public static List<Piece> Get_Pieces()
        {
            var pieces = new Piece[]{
                new Piece() { PieceNumber = 1, TopSide = 1, RightSide = 17, BottomSide = 0, LeftSide = 0 },
                new Piece() { PieceNumber = 2, TopSide = 1, RightSide = 5, BottomSide = 0, LeftSide = 0 },
                new Piece() { PieceNumber = 3, TopSide = 9, RightSide = 17, BottomSide = 0, LeftSide = 0 },
                new Piece() { PieceNumber = 4, TopSide = 17, RightSide = 9, BottomSide = 0, LeftSide = 0 },
                new Piece() { PieceNumber = 5, TopSide = 2, RightSide = 1, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 6, TopSide = 10, RightSide = 9, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 7, TopSide = 6, RightSide = 1, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 8, TopSide = 6, RightSide = 13, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 9, TopSide = 11, RightSide = 17, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 10, TopSide = 7, RightSide = 5, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 11, TopSide = 15, RightSide = 9, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 12, TopSide = 8, RightSide = 5, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 13, TopSide = 8, RightSide = 13, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 14, TopSide = 21, RightSide = 5, BottomSide = 0, LeftSide = 1 },
                new Piece() { PieceNumber = 15, TopSide = 10, RightSide = 1, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 16, TopSide = 18, RightSide = 17, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 17, TopSide = 14, RightSide = 13, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 18, TopSide = 19, RightSide = 13, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 19, TopSide = 7, RightSide = 9, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 20, TopSide = 15, RightSide = 9, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 21, TopSide = 4, RightSide = 5, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 22, TopSide = 12, RightSide = 1, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 23, TopSide = 12, RightSide = 13, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 24, TopSide = 20, RightSide = 1, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 25, TopSide = 21, RightSide = 1, BottomSide = 0, LeftSide = 9 },
                new Piece() { PieceNumber = 26, TopSide = 2, RightSide = 9, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 27, TopSide = 2, RightSide = 17, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 28, TopSide = 10, RightSide = 17, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 29, TopSide = 18, RightSide = 17, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 30, TopSide = 7, RightSide = 13, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 31, TopSide = 15, RightSide = 9, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 32, TopSide = 20, RightSide = 17, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 33, TopSide = 8, RightSide = 9, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 34, TopSide = 8, RightSide = 5, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 35, TopSide = 16, RightSide = 13, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 36, TopSide = 22, RightSide = 5, BottomSide = 0, LeftSide = 17 },
                new Piece() { PieceNumber = 37, TopSide = 18, RightSide = 1, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 38, TopSide = 3, RightSide = 13, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 39, TopSide = 11, RightSide = 13, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 40, TopSide = 19, RightSide = 9, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 41, TopSide = 19, RightSide = 17, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 42, TopSide = 15, RightSide = 1, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 43, TopSide = 15, RightSide = 9, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 44, TopSide = 15, RightSide = 17, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 45, TopSide = 4, RightSide = 1, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 46, TopSide = 20, RightSide = 5, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 47, TopSide = 8, RightSide = 5, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 48, TopSide = 16, RightSide = 5, BottomSide = 0, LeftSide = 5 },
                new Piece() { PieceNumber = 49, TopSide = 2, RightSide = 13, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 50, TopSide = 10, RightSide = 1, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 51, TopSide = 10, RightSide = 9, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 52, TopSide = 6, RightSide = 1, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 53, TopSide = 7, RightSide = 5, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 54, TopSide = 4, RightSide = 5, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 55, TopSide = 4, RightSide = 13, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 56, TopSide = 8, RightSide = 17, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 57, TopSide = 16, RightSide = 1, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 58, TopSide = 16, RightSide = 13, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 59, TopSide = 21, RightSide = 9, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 60, TopSide = 22, RightSide = 17, BottomSide = 0, LeftSide = 13 },
                new Piece() { PieceNumber = 61, TopSide = 6, RightSide = 18, BottomSide = 2, LeftSide = 2 },
                new Piece() { PieceNumber = 62, TopSide = 14, RightSide = 7, BottomSide = 2, LeftSide = 2 },
                new Piece() { PieceNumber = 63, TopSide = 10, RightSide = 3, BottomSide = 2, LeftSide = 10 },
                new Piece() { PieceNumber = 64, TopSide = 2, RightSide = 8, BottomSide = 2, LeftSide = 18 },
                new Piece() { PieceNumber = 65, TopSide = 18, RightSide = 22, BottomSide = 2, LeftSide = 18 },
                new Piece() { PieceNumber = 66, TopSide = 14, RightSide = 14, BottomSide = 2, LeftSide = 18 },
                new Piece() { PieceNumber = 67, TopSide = 11, RightSide = 10, BottomSide = 2, LeftSide = 18 },
                new Piece() { PieceNumber = 68, TopSide = 20, RightSide = 6, BottomSide = 2, LeftSide = 18 },
                new Piece() { PieceNumber = 69, TopSide = 22, RightSide = 8, BottomSide = 2, LeftSide = 18 },
                new Piece() { PieceNumber = 70, TopSide = 3, RightSide = 7, BottomSide = 2, LeftSide = 3 },
                new Piece() { PieceNumber = 71, TopSide = 7, RightSide = 12, BottomSide = 2, LeftSide = 3 },
                new Piece() { PieceNumber = 72, TopSide = 14, RightSide = 18, BottomSide = 2, LeftSide = 11 },
                new Piece() { PieceNumber = 73, TopSide = 15, RightSide = 4, BottomSide = 2, LeftSide = 11 },
                new Piece() { PieceNumber = 74, TopSide = 20, RightSide = 15, BottomSide = 2, LeftSide = 11 },
                new Piece() { PieceNumber = 75, TopSide = 8, RightSide = 3, BottomSide = 2, LeftSide = 11 },
                new Piece() { PieceNumber = 76, TopSide = 14, RightSide = 15, BottomSide = 2, LeftSide = 19 },
                new Piece() { PieceNumber = 77, TopSide = 19, RightSide = 15, BottomSide = 2, LeftSide = 19 },
                new Piece() { PieceNumber = 78, TopSide = 3, RightSide = 16, BottomSide = 2, LeftSide = 7 },
                new Piece() { PieceNumber = 79, TopSide = 20, RightSide = 3, BottomSide = 2, LeftSide = 7 },
                new Piece() { PieceNumber = 80, TopSide = 16, RightSide = 21, BottomSide = 2, LeftSide = 7 },
                new Piece() { PieceNumber = 81, TopSide = 19, RightSide = 18, BottomSide = 2, LeftSide = 15 },
                new Piece() { PieceNumber = 82, TopSide = 18, RightSide = 18, BottomSide = 2, LeftSide = 4 },
                new Piece() { PieceNumber = 83, TopSide = 11, RightSide = 4, BottomSide = 2, LeftSide = 4 },
                new Piece() { PieceNumber = 84, TopSide = 18, RightSide = 19, BottomSide = 2, LeftSide = 12 },
                new Piece() { PieceNumber = 85, TopSide = 6, RightSide = 14, BottomSide = 2, LeftSide = 12 },
                new Piece() { PieceNumber = 86, TopSide = 8, RightSide = 12, BottomSide = 2, LeftSide = 12 },
                new Piece() { PieceNumber = 87, TopSide = 16, RightSide = 20, BottomSide = 2, LeftSide = 12 },
                new Piece() { PieceNumber = 88, TopSide = 2, RightSide = 21, BottomSide = 2, LeftSide = 20 },
                new Piece() { PieceNumber = 89, TopSide = 6, RightSide = 22, BottomSide = 2, LeftSide = 20 },
                new Piece() { PieceNumber = 90, TopSide = 4, RightSide = 16, BottomSide = 2, LeftSide = 20 },
                new Piece() { PieceNumber = 91, TopSide = 11, RightSide = 12, BottomSide = 2, LeftSide = 8 },
                new Piece() { PieceNumber = 92, TopSide = 19, RightSide = 15, BottomSide = 2, LeftSide = 8 },
                new Piece() { PieceNumber = 93, TopSide = 19, RightSide = 4, BottomSide = 2, LeftSide = 8 },
                new Piece() { PieceNumber = 94, TopSide = 4, RightSide = 21, BottomSide = 2, LeftSide = 8 },
                new Piece() { PieceNumber = 95, TopSide = 12, RightSide = 14, BottomSide = 2, LeftSide = 8 },
                new Piece() { PieceNumber = 96, TopSide = 21, RightSide = 3, BottomSide = 2, LeftSide = 21 },
                new Piece() { PieceNumber = 97, TopSide = 4, RightSide = 19, BottomSide = 2, LeftSide = 22 },
                new Piece() { PieceNumber = 98, TopSide = 20, RightSide = 8, BottomSide = 2, LeftSide = 22 },
                new Piece() { PieceNumber = 99, TopSide = 21, RightSide = 6, BottomSide = 2, LeftSide = 22 },
                new Piece() { PieceNumber = 100, TopSide = 22, RightSide = 21, BottomSide = 2, LeftSide = 22 },
                new Piece() { PieceNumber = 101, TopSide = 12, RightSide = 15, BottomSide = 10, LeftSide = 10 },
                new Piece() { PieceNumber = 102, TopSide = 12, RightSide = 16, BottomSide = 10, LeftSide = 10 },
                new Piece() { PieceNumber = 103, TopSide = 16, RightSide = 19, BottomSide = 10, LeftSide = 10 },
                new Piece() { PieceNumber = 104, TopSide = 22, RightSide = 6, BottomSide = 10, LeftSide = 10 },
                new Piece() { PieceNumber = 105, TopSide = 4, RightSide = 15, BottomSide = 10, LeftSide = 18 },
                new Piece() { PieceNumber = 106, TopSide = 3, RightSide = 8, BottomSide = 10, LeftSide = 6 },
                new Piece() { PieceNumber = 107, TopSide = 19, RightSide = 8, BottomSide = 10, LeftSide = 6 },
                new Piece() { PieceNumber = 108, TopSide = 4, RightSide = 15, BottomSide = 10, LeftSide = 6 },
                new Piece() { PieceNumber = 109, TopSide = 16, RightSide = 11, BottomSide = 10, LeftSide = 6 },
                new Piece() { PieceNumber = 110, TopSide = 15, RightSide = 12, BottomSide = 10, LeftSide = 14 },
                new Piece() { PieceNumber = 111, TopSide = 12, RightSide = 15, BottomSide = 10, LeftSide = 14 },
                new Piece() { PieceNumber = 112, TopSide = 20, RightSide = 19, BottomSide = 10, LeftSide = 3 },
                new Piece() { PieceNumber = 113, TopSide = 20, RightSide = 16, BottomSide = 10, LeftSide = 3 },
                new Piece() { PieceNumber = 114, TopSide = 14, RightSide = 4, BottomSide = 10, LeftSide = 11 },
                new Piece() { PieceNumber = 115, TopSide = 7, RightSide = 12, BottomSide = 10, LeftSide = 11 },
                new Piece() { PieceNumber = 116, TopSide = 12, RightSide = 11, BottomSide = 10, LeftSide = 11 },
                new Piece() { PieceNumber = 117, TopSide = 22, RightSide = 16, BottomSide = 10, LeftSide = 11 },
                new Piece() { PieceNumber = 118, TopSide = 3, RightSide = 21, BottomSide = 10, LeftSide = 19 },
                new Piece() { PieceNumber = 119, TopSide = 16, RightSide = 12, BottomSide = 10, LeftSide = 7 },
                new Piece() { PieceNumber = 120, TopSide = 8, RightSide = 22, BottomSide = 10, LeftSide = 15 },
                new Piece() { PieceNumber = 121, TopSide = 14, RightSide = 22, BottomSide = 10, LeftSide = 4 },
                new Piece() { PieceNumber = 122, TopSide = 6, RightSide = 16, BottomSide = 10, LeftSide = 20 },
                new Piece() { PieceNumber = 123, TopSide = 14, RightSide = 19, BottomSide = 10, LeftSide = 20 },
                new Piece() { PieceNumber = 124, TopSide = 20, RightSide = 15, BottomSide = 10, LeftSide = 20 },
                new Piece() { PieceNumber = 125, TopSide = 12, RightSide = 22, BottomSide = 10, LeftSide = 8 },
                new Piece() { PieceNumber = 126, TopSide = 21, RightSide = 15, BottomSide = 10, LeftSide = 8 },
                new Piece() { PieceNumber = 127, TopSide = 14, RightSide = 6, BottomSide = 10, LeftSide = 16 },
                new Piece() { PieceNumber = 128, TopSide = 19, RightSide = 21, BottomSide = 10, LeftSide = 16 },
                new Piece() { PieceNumber = 129, TopSide = 4, RightSide = 3, BottomSide = 10, LeftSide = 16 },
                new Piece() { PieceNumber = 130, TopSide = 20, RightSide = 8, BottomSide = 10, LeftSide = 16 },
                new Piece() { PieceNumber = 131, TopSide = 6, RightSide = 20, BottomSide = 10, LeftSide = 21 },
                new Piece() { PieceNumber = 132, TopSide = 12, RightSide = 14, BottomSide = 10, LeftSide = 21 },
                new Piece() { PieceNumber = 133, TopSide = 14, RightSide = 16, BottomSide = 10, LeftSide = 22 },
                new Piece() { PieceNumber = 134, TopSide = 11, RightSide = 4, BottomSide = 10, LeftSide = 22 },
                new Piece() { PieceNumber = 135, TopSide = 4, RightSide = 3, BottomSide = 10, LeftSide = 22 },
                new Piece() { PieceNumber = 136, TopSide = 16, RightSide = 20, BottomSide = 10, LeftSide = 22 },
                new Piece() { PieceNumber = 137, TopSide = 20, RightSide = 7, BottomSide = 18, LeftSide = 18 },
                new Piece() { PieceNumber = 138, TopSide = 6, RightSide = 3, BottomSide = 18, LeftSide = 6 },
                new Piece() { PieceNumber = 139, TopSide = 6, RightSide = 11, BottomSide = 18, LeftSide = 6 },
                new Piece() { PieceNumber = 140, TopSide = 6, RightSide = 12, BottomSide = 18, LeftSide = 6 },
                new Piece() { PieceNumber = 141, TopSide = 19, RightSide = 21, BottomSide = 18, LeftSide = 6 },
                new Piece() { PieceNumber = 142, TopSide = 15, RightSide = 6, BottomSide = 18, LeftSide = 6 },
                new Piece() { PieceNumber = 143, TopSide = 16, RightSide = 12, BottomSide = 18, LeftSide = 6 },
                new Piece() { PieceNumber = 144, TopSide = 21, RightSide = 21, BottomSide = 18, LeftSide = 6 },
                new Piece() { PieceNumber = 145, TopSide = 3, RightSide = 4, BottomSide = 18, LeftSide = 14 },
                new Piece() { PieceNumber = 146, TopSide = 18, RightSide = 12, BottomSide = 18, LeftSide = 3 },
                new Piece() { PieceNumber = 147, TopSide = 18, RightSide = 22, BottomSide = 18, LeftSide = 3 },
                new Piece() { PieceNumber = 148, TopSide = 3, RightSide = 14, BottomSide = 18, LeftSide = 3 },
                new Piece() { PieceNumber = 149, TopSide = 15, RightSide = 12, BottomSide = 18, LeftSide = 3 },
                new Piece() { PieceNumber = 150, TopSide = 6, RightSide = 11, BottomSide = 18, LeftSide = 19 },
                new Piece() { PieceNumber = 151, TopSide = 4, RightSide = 22, BottomSide = 18, LeftSide = 19 },
                new Piece() { PieceNumber = 152, TopSide = 11, RightSide = 11, BottomSide = 18, LeftSide = 7 },
                new Piece() { PieceNumber = 153, TopSide = 11, RightSide = 19, BottomSide = 18, LeftSide = 7 },
                new Piece() { PieceNumber = 154, TopSide = 22, RightSide = 16, BottomSide = 18, LeftSide = 7 },
                new Piece() { PieceNumber = 155, TopSide = 7, RightSide = 7, BottomSide = 18, LeftSide = 4 },
                new Piece() { PieceNumber = 156, TopSide = 7, RightSide = 12, BottomSide = 18, LeftSide = 4 },
                new Piece() { PieceNumber = 157, TopSide = 22, RightSide = 7, BottomSide = 18, LeftSide = 4 },
                new Piece() { PieceNumber = 158, TopSide = 7, RightSide = 16, BottomSide = 18, LeftSide = 20 },
                new Piece() { PieceNumber = 159, TopSide = 8, RightSide = 6, BottomSide = 18, LeftSide = 20 },
                new Piece() { PieceNumber = 160, TopSide = 21, RightSide = 21, BottomSide = 18, LeftSide = 8 },
                new Piece() { PieceNumber = 161, TopSide = 6, RightSide = 20, BottomSide = 18, LeftSide = 16 },
                new Piece() { PieceNumber = 162, TopSide = 14, RightSide = 20, BottomSide = 18, LeftSide = 16 },
                new Piece() { PieceNumber = 163, TopSide = 15, RightSide = 11, BottomSide = 18, LeftSide = 22 },
                new Piece() { PieceNumber = 164, TopSide = 4, RightSide = 16, BottomSide = 18, LeftSide = 22 },
                new Piece() { PieceNumber = 165, TopSide = 3, RightSide = 4, BottomSide = 6, LeftSide = 14 },
                new Piece() { PieceNumber = 166, TopSide = 4, RightSide = 8, BottomSide = 6, LeftSide = 14 },
                new Piece() { PieceNumber = 167, TopSide = 3, RightSide = 3, BottomSide = 6, LeftSide = 11 },
                new Piece() { PieceNumber = 168, TopSide = 11, RightSide = 15, BottomSide = 6, LeftSide = 19 },
                new Piece() { PieceNumber = 169, TopSide = 19, RightSide = 21, BottomSide = 6, LeftSide = 19 },
                new Piece() { PieceNumber = 170, TopSide = 4, RightSide = 8, BottomSide = 6, LeftSide = 7 },
                new Piece() { PieceNumber = 171, TopSide = 20, RightSide = 16, BottomSide = 6, LeftSide = 7 },
                new Piece() { PieceNumber = 172, TopSide = 21, RightSide = 11, BottomSide = 6, LeftSide = 7 },
                new Piece() { PieceNumber = 173, TopSide = 15, RightSide = 15, BottomSide = 6, LeftSide = 15 },
                new Piece() { PieceNumber = 174, TopSide = 12, RightSide = 20, BottomSide = 6, LeftSide = 15 },
                new Piece() { PieceNumber = 175, TopSide = 7, RightSide = 21, BottomSide = 6, LeftSide = 4 },
                new Piece() { PieceNumber = 176, TopSide = 7, RightSide = 19, BottomSide = 6, LeftSide = 12 },
                new Piece() { PieceNumber = 177, TopSide = 14, RightSide = 4, BottomSide = 6, LeftSide = 20 },
                new Piece() { PieceNumber = 178, TopSide = 12, RightSide = 16, BottomSide = 6, LeftSide = 8 },
                new Piece() { PieceNumber = 179, TopSide = 8, RightSide = 15, BottomSide = 6, LeftSide = 8 },
                new Piece() { PieceNumber = 180, TopSide = 7, RightSide = 16, BottomSide = 6, LeftSide = 16 },
                new Piece() { PieceNumber = 181, TopSide = 11, RightSide = 16, BottomSide = 6, LeftSide = 21 },
                new Piece() { PieceNumber = 182, TopSide = 7, RightSide = 11, BottomSide = 6, LeftSide = 21 },
                new Piece() { PieceNumber = 183, TopSide = 19, RightSide = 8, BottomSide = 14, LeftSide = 14 },
                new Piece() { PieceNumber = 184, TopSide = 22, RightSide = 7, BottomSide = 14, LeftSide = 3 },
                new Piece() { PieceNumber = 185, TopSide = 19, RightSide = 12, BottomSide = 14, LeftSide = 11 },
                new Piece() { PieceNumber = 186, TopSide = 8, RightSide = 8, BottomSide = 14, LeftSide = 11 },
                new Piece() { PieceNumber = 187, TopSide = 21, RightSide = 7, BottomSide = 14, LeftSide = 19 },
                new Piece() { PieceNumber = 188, TopSide = 14, RightSide = 21, BottomSide = 14, LeftSide = 7 },
                new Piece() { PieceNumber = 189, TopSide = 3, RightSide = 19, BottomSide = 14, LeftSide = 7 },
                new Piece() { PieceNumber = 190, TopSide = 16, RightSide = 19, BottomSide = 14, LeftSide = 7 },
                new Piece() { PieceNumber = 191, TopSide = 3, RightSide = 3, BottomSide = 14, LeftSide = 15 },
                new Piece() { PieceNumber = 192, TopSide = 15, RightSide = 20, BottomSide = 14, LeftSide = 15 },
                new Piece() { PieceNumber = 193, TopSide = 11, RightSide = 7, BottomSide = 14, LeftSide = 4 },
                new Piece() { PieceNumber = 194, TopSide = 21, RightSide = 11, BottomSide = 14, LeftSide = 12 },
                new Piece() { PieceNumber = 195, TopSide = 21, RightSide = 22, BottomSide = 14, LeftSide = 12 },
                new Piece() { PieceNumber = 196, TopSide = 22, RightSide = 15, BottomSide = 14, LeftSide = 12 },
                new Piece() { PieceNumber = 197, TopSide = 11, RightSide = 22, BottomSide = 14, LeftSide = 20 },
                new Piece() { PieceNumber = 198, TopSide = 19, RightSide = 8, BottomSide = 14, LeftSide = 20 },
                new Piece() { PieceNumber = 199, TopSide = 20, RightSide = 20, BottomSide = 14, LeftSide = 20 },
                new Piece() { PieceNumber = 200, TopSide = 19, RightSide = 3, BottomSide = 14, LeftSide = 8 },
                new Piece() { PieceNumber = 201, TopSide = 21, RightSide = 8, BottomSide = 14, LeftSide = 16 },
                new Piece() { PieceNumber = 202, TopSide = 22, RightSide = 7, BottomSide = 14, LeftSide = 16 },
                new Piece() { PieceNumber = 203, TopSide = 12, RightSide = 19, BottomSide = 14, LeftSide = 21 },
                new Piece() { PieceNumber = 204, TopSide = 12, RightSide = 8, BottomSide = 14, LeftSide = 21 },
                new Piece() { PieceNumber = 205, TopSide = 16, RightSide = 3, BottomSide = 14, LeftSide = 21 },
                new Piece() { PieceNumber = 206, TopSide = 22, RightSide = 21, BottomSide = 14, LeftSide = 21 },
                new Piece() { PieceNumber = 207, TopSide = 22, RightSide = 7, BottomSide = 3, LeftSide = 3 },
                new Piece() { PieceNumber = 208, TopSide = 19, RightSide = 22, BottomSide = 3, LeftSide = 11 },
                new Piece() { PieceNumber = 209, TopSide = 8, RightSide = 15, BottomSide = 3, LeftSide = 11 },
                new Piece() { PieceNumber = 210, TopSide = 11, RightSide = 19, BottomSide = 3, LeftSide = 7 },
                new Piece() { PieceNumber = 211, TopSide = 16, RightSide = 15, BottomSide = 3, LeftSide = 7 },
                new Piece() { PieceNumber = 212, TopSide = 3, RightSide = 16, BottomSide = 3, LeftSide = 15 },
                new Piece() { PieceNumber = 213, TopSide = 8, RightSide = 8, BottomSide = 3, LeftSide = 4 },
                new Piece() { PieceNumber = 214, TopSide = 3, RightSide = 20, BottomSide = 3, LeftSide = 12 },
                new Piece() { PieceNumber = 215, TopSide = 4, RightSide = 22, BottomSide = 3, LeftSide = 12 },
                new Piece() { PieceNumber = 216, TopSide = 22, RightSide = 21, BottomSide = 3, LeftSide = 12 },
                new Piece() { PieceNumber = 217, TopSide = 19, RightSide = 15, BottomSide = 3, LeftSide = 20 },
                new Piece() { PieceNumber = 218, TopSide = 4, RightSide = 12, BottomSide = 3, LeftSide = 16 },
                new Piece() { PieceNumber = 219, TopSide = 11, RightSide = 4, BottomSide = 3, LeftSide = 21 },
                new Piece() { PieceNumber = 220, TopSide = 11, RightSide = 16, BottomSide = 3, LeftSide = 22 },
                new Piece() { PieceNumber = 221, TopSide = 21, RightSide = 21, BottomSide = 3, LeftSide = 22 },
                new Piece() { PieceNumber = 222, TopSide = 21, RightSide = 22, BottomSide = 3, LeftSide = 22 },
                new Piece() { PieceNumber = 223, TopSide = 12, RightSide = 22, BottomSide = 11, LeftSide = 11 },
                new Piece() { PieceNumber = 224, TopSide = 20, RightSide = 7, BottomSide = 11, LeftSide = 11 },
                new Piece() { PieceNumber = 225, TopSide = 16, RightSide = 15, BottomSide = 11, LeftSide = 11 },
                new Piece() { PieceNumber = 226, TopSide = 19, RightSide = 15, BottomSide = 11, LeftSide = 7 },
                new Piece() { PieceNumber = 227, TopSide = 12, RightSide = 12, BottomSide = 11, LeftSide = 7 },
                new Piece() { PieceNumber = 228, TopSide = 19, RightSide = 8, BottomSide = 11, LeftSide = 4 },
                new Piece() { PieceNumber = 229, TopSide = 7, RightSide = 22, BottomSide = 11, LeftSide = 20 },
                new Piece() { PieceNumber = 230, TopSide = 16, RightSide = 8, BottomSide = 11, LeftSide = 20 },
                new Piece() { PieceNumber = 231, TopSide = 12, RightSide = 20, BottomSide = 11, LeftSide = 8 },
                new Piece() { PieceNumber = 232, TopSide = 12, RightSide = 21, BottomSide = 11, LeftSide = 8 },
                new Piece() { PieceNumber = 233, TopSide = 19, RightSide = 20, BottomSide = 19, LeftSide = 19 },
                new Piece() { PieceNumber = 234, TopSide = 16, RightSide = 4, BottomSide = 19, LeftSide = 7 },
                new Piece() { PieceNumber = 235, TopSide = 7, RightSide = 4, BottomSide = 19, LeftSide = 4 },
                new Piece() { PieceNumber = 236, TopSide = 7, RightSide = 20, BottomSide = 19, LeftSide = 4 },
                new Piece() { PieceNumber = 237, TopSide = 12, RightSide = 15, BottomSide = 19, LeftSide = 4 },
                new Piece() { PieceNumber = 238, TopSide = 4, RightSide = 16, BottomSide = 19, LeftSide = 12 },
                new Piece() { PieceNumber = 239, TopSide = 15, RightSide = 22, BottomSide = 19, LeftSide = 20 },
                new Piece() { PieceNumber = 240, TopSide = 21, RightSide = 15, BottomSide = 19, LeftSide = 20 },
                new Piece() { PieceNumber = 241, TopSide = 7, RightSide = 21, BottomSide = 19, LeftSide = 8 },
                new Piece() { PieceNumber = 242, TopSide = 4, RightSide = 21, BottomSide = 19, LeftSide = 8 },
                new Piece() { PieceNumber = 243, TopSide = 15, RightSide = 12, BottomSide = 7, LeftSide = 15 },
                new Piece() { PieceNumber = 244, TopSide = 20, RightSide = 8, BottomSide = 7, LeftSide = 15 },
                new Piece() { PieceNumber = 245, TopSide = 22, RightSide = 20, BottomSide = 7, LeftSide = 4 },
                new Piece() { PieceNumber = 246, TopSide = 16, RightSide = 22, BottomSide = 7, LeftSide = 21 },
                new Piece() { PieceNumber = 247, TopSide = 21, RightSide = 22, BottomSide = 15, LeftSide = 15 },
                new Piece() { PieceNumber = 248, TopSide = 12, RightSide = 4, BottomSide = 15, LeftSide = 4 },
                new Piece() { PieceNumber = 249, TopSide = 4, RightSide = 21, BottomSide = 15, LeftSide = 12 },
                new Piece() { PieceNumber = 250, TopSide = 16, RightSide = 21, BottomSide = 15, LeftSide = 20 },
                new Piece() { PieceNumber = 251, TopSide = 22, RightSide = 8, BottomSide = 4, LeftSide = 4 },
                new Piece() { PieceNumber = 252, TopSide = 8, RightSide = 12, BottomSide = 4, LeftSide = 12 },
                new Piece() { PieceNumber = 253, TopSide = 16, RightSide = 20, BottomSide = 12, LeftSide = 8 },
                new Piece() { PieceNumber = 254, TopSide = 21, RightSide = 16, BottomSide = 20, LeftSide = 16 },
                new Piece() { PieceNumber = 255, TopSide = 16, RightSide = 22, BottomSide = 20, LeftSide = 22 },
                new Piece() { PieceNumber = 256, TopSide = 21, RightSide = 22, BottomSide = 8, LeftSide = 22 }
            };

            if (pieces.Count() != 256)
                throw new Exception("You need 256 pieces!!");

            return pieces.ToList();
        }
    }
}
