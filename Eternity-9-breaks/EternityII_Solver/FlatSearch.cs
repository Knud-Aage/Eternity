using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;

namespace EternityII_Solver
{
    // Same search as SolvePuzzle(), same order of every step, on flat native tables.
    partial class Program
    {
        // Packed candidate: bits 0-7 piece number - 1, 8-12 top colour, 13-21 right colour * 23,
        // 22-24 heuristic sides, 25-31 breaks (127 = end of the bucket).
        const uint END = 127u << 25;

        // Fixed per step of the fill order.
        unsafe struct Step
        {
            public uint* Offsets;       // [529] -> index of the bucket's first candidate in Data
            public uint* Data;
            public int MinHeuristic;
            public short Left, Below;   // step numbers of the two neighbours; 256 = outside the board (colour 0)
            public byte BreakCeiling, MaxBreaksHere;
        }

        // What the search changes.
        unsafe struct Place
        {
            public uint* Next;          // next candidate to try
            public ushort Right23;
            public byte Top, Piece, Breaks, Heuristic;
        }

        sealed unsafe class FlatTable
        {
            public uint* Offsets, Data;
            public RotatedPiece[] Original; // same index as Data; only read when a board is reported

            public FlatTable(RotatedPiece[][] t)
            {
                int n = t.Sum(b => (b == null ? 0 : b.Length) + 1);
                Offsets = (uint*)NativeMemory.AlignedAlloc(529 * 4, 64);
                Data = (uint*)NativeMemory.AlignedAlloc((nuint)(n * 4), 64);
                Original = new RotatedPiece[n];
                uint at = 0;
                for (int k = 0; k < 529; k++)
                {
                    Offsets[k] = at;
                    if (t[k] != null)
                    {
                        foreach (var p in t[k])
                        {
                            Original[at] = p;
                            Data[at++] = (uint)(p.PieceNumber - 1) | (uint)p.TopSide << 8 | (uint)(p.RightSide * 23) << 13
                                       | (uint)p.Heuristic_Side_Count << 22 | (uint)p.Break_Count << 25;
                        }
                    }
                    Data[at++] = END;
                }
            }

            public void Free() { NativeMemory.AlignedFree(Offsets); NativeMemory.AlignedFree(Data); }
        }

        // keyed by array identity (arrays use reference equality by default)
        static readonly Dictionary<RotatedPiece[][], FlatTable> flat = new Dictionary<RotatedPiece[][], FlatTable>();

        // Once per generation, after Prepare_Pieces_And_Heuristics().
        static void Prepare_Flat()
        {
            foreach (var f in flat.Values) f.Free();
            flat.Clear();
            foreach (var t in master_piece_lookup)
                if (t != null && !flat.ContainsKey(t)) flat[t] = new FlatTable(t);
        }

        static unsafe long[] SolvePuzzleFlat()
        {
            // Identical random choices to SolvePuzzle().
            Random rand = new Random();
            var bottom_sides = new RotatedPiece[529][];
            foreach (var m in bottom_side_pieces_rotated)
                bottom_sides[m.Key] = m.Value.OrderByDescending(x => (x.RotatedPiece.Heuristic_Side_Count > 0 ? 100 : 0) + rand.Next(0, 99)).Select(x => x.RotatedPiece).ToArray();
            RotatedPiece first = corners[0].ToList().OrderBy(x => rand.Next(1, 1000)).First();

            var bottomTable = new FlatTable(bottom_sides);
            var tableOf = new FlatTable[256];
            var stepOfCell = new int[256];
            for (int i = 0; i < 256; i++) stepOfCell[board_search_sequence[i].Row * 16 + board_search_sequence[i].Column] = i;

            // stackalloc memory is zeroed by .NET (no SkipLocalsInit here)
            Step* steps = stackalloc Step[256];
            Place* st = stackalloc Place[257];
            byte* used = stackalloc byte[256];
            long* entered = stackalloc long[258];
            for (int i = 1; i < 256; i++)
            {
                int row = board_search_sequence[i].Row, col = board_search_sequence[i].Column;
                FlatTable t = row == 0 ? (col < 15 ? bottomTable : flat[corners]) : flat[master_piece_lookup[row * 16 + col]];
                tableOf[i] = t;
                steps[i].Offsets = t.Offsets;
                steps[i].Data = t.Data;
                steps[i].Left = (short)(col == 0 ? 256 : stepOfCell[row * 16 + col - 1]);
                steps[i].Below = (short)(row == 0 ? 256 : stepOfCell[(row - 1) * 16 + col]);
                if ((col > 0 && steps[i].Left >= i) || (row > 0 && steps[i].Below >= i)) throw new Exception("neighbour filled later than step " + i);
                steps[i].MinHeuristic = i <= max_heuristic_index ? heuristic_array[i] : 0;
                steps[i].BreakCeiling = break_array[i];
                steps[i].MaxBreaksHere = (byte)(Util.DOUBLE_BREAK_ENABLED && i == Util.DOUBLE_BREAK_STEP ? 2 : 1);
            }

            st[0].Right23 = (ushort)(first.RightSide * 23);
            st[0].Top = first.TopSide;
            st[0].Piece = (byte)(first.PieceNumber - 1);
            st[0].Heuristic = first.Heuristic_Side_Count;
            used[first.PieceNumber - 1] = 1;

            int s = 1, max = 1;
            long budget = node_cap;
            uint* p;

        forward:
            entered[s]++;
            if (s > max)
            {
                max = s;
                if (s >= 246)
                {
                    var b = new RotatedPiece[256];
                    b[0] = first;
                    for (int i = 1; i < s; i++)
                        b[board_search_sequence[i].Row * 16 + board_search_sequence[i].Column] = tableOf[i].Original[st[i].Next - 1 - steps[i].Data];
                    Util.Save_Board(b, (ushort)s);
                    if (s >= 256) goto done;
                }
            }
            if (--budget < 0) goto done;
            p = steps[s].Data + steps[s].Offsets[st[steps[s].Left].Right23 + st[steps[s].Below].Top];

        scan:
            {
                Step* q = steps + s;
                Place* prev = st + s - 1;
                int cap = q->BreakCeiling - prev->Breaks;
                if (cap > q->MaxBreaksHere) cap = q->MaxBreaksHere;
                uint limit = (uint)(cap + 1) << 25;
                int need = q->MinHeuristic - prev->Heuristic;
                while (true)
                {
                    uint c = *p++;
                    if (c >= limit) break;
                    if (used[(byte)c] != 0) continue;
                    int h = (int)(c >> 22) & 7;
                    if (h < need) break;
                    used[(byte)c] = 1;
                    Place* me = st + s;
                    me->Next = p;
                    me->Right23 = (ushort)((c >> 13) & 511);
                    me->Top = (byte)((c >> 8) & 31);
                    me->Piece = (byte)c;
                    me->Breaks = (byte)(prev->Breaks + (c >> 25));
                    me->Heuristic = (byte)(prev->Heuristic + h);
                    s++;
                    goto forward;
                }
            }

            s--;
            if (s == 0) goto done;   // whole tree searched; the original would read outside the board here (never seen)
            if (--budget < 0) goto done;
            used[st[s].Piece] = 0;
            p = st[s].Next;
            goto scan;

        done:
            // Visits of step i = times entered + times stepped back into it.
            // Every entry of i+1 has been stepped back out of, except the one still open when the search stands at i+1 or deeper.
            var counts = new long[257];
            for (int i = 1; i <= 256; i++)
                counts[i] = entered[i] + entered[i + 1] - (s >= i + 1 ? 1 : 0);
            bottomTable.Free();
            return counts;
        }
    }
}
