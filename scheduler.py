import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import random
import copy

class Process:
    def __init__(self, pid, arrival, burst, priority=0):
        self.pid      = pid
        self.arrival  = arrival
        self.burst    = burst
        self.priority = priority
        self.start_time      = 0
        self.finish_time     = 0
        self.waiting_time    = 0
        self.turnaround_time = 0

    def __repr__(self):
        return f"P{self.pid}(arr={self.arrival},burst={self.burst},pri={self.priority})"


def fcfs(processes):
    """First Come First Serve (non-preemptive)."""
    procs = sorted(copy.deepcopy(processes), key=lambda p: (p.arrival, p.pid))
    timeline = []
    time = 0
    for p in procs:
        if time < p.arrival:
            time = p.arrival
        p.start_time      = time
        p.finish_time     = time + p.burst
        p.turnaround_time = p.finish_time - p.arrival
        p.waiting_time    = p.turnaround_time - p.burst
        timeline.append((p.pid, p.start_time, p.finish_time))
        time = p.finish_time
    return procs, timeline


def sjf(processes):
    """Shortest Job First (non-preemptive)."""
    procs     = copy.deepcopy(processes)
    done      = []
    timeline  = []
    time      = 0
    remaining = list(procs)

    while remaining:
        available = [p for p in remaining if p.arrival <= time]
        if not available:
            time = min(p.arrival for p in remaining)
            continue
        p = min(available, key=lambda x: (x.burst, x.pid))
        remaining.remove(p)
        if time < p.arrival:
            time = p.arrival
        p.start_time      = time
        p.finish_time     = time + p.burst
        p.turnaround_time = p.finish_time - p.arrival
        p.waiting_time    = p.turnaround_time - p.burst
        timeline.append((p.pid, p.start_time, p.finish_time))
        time = p.finish_time
        done.append(p)
    return done, timeline


def round_robin(processes, quantum):
    """Round Robin with configurable time quantum."""
    procs       = copy.deepcopy(processes)
    procs       = sorted(procs, key=lambda p: (p.arrival, p.pid))
    remaining   = {p.pid: p.burst for p in procs}
    timeline    = []
    time        = 0
    arrived     = set()
    proc_map    = {p.pid: p for p in procs}
    first_start = {}
    ready_queue = []
    all_procs   = sorted(procs, key=lambda p: p.arrival)
    idx         = 0

    while idx < len(all_procs) and all_procs[idx].arrival <= time:
        ready_queue.append(all_procs[idx].pid)
        arrived.add(all_procs[idx].pid)
        idx += 1

    while ready_queue or idx < len(all_procs):
        if not ready_queue:
            time = all_procs[idx].arrival
            while idx < len(all_procs) and all_procs[idx].arrival <= time:
                ready_queue.append(all_procs[idx].pid)
                arrived.add(all_procs[idx].pid)
                idx += 1

        pid     = ready_queue.pop(0)
        p       = proc_map[pid]
        run_for = min(quantum, remaining[pid])

        if pid not in first_start:
            first_start[pid] = time

        timeline.append((pid, time, time + run_for))
        time           += run_for
        remaining[pid] -= run_for

        newly_arrived = []
        while idx < len(all_procs) and all_procs[idx].arrival <= time:
            if all_procs[idx].pid not in arrived:
                newly_arrived.append(all_procs[idx].pid)
                arrived.add(all_procs[idx].pid)
            idx += 1

        if remaining[pid] > 0:
            ready_queue.extend(newly_arrived)
            ready_queue.append(pid)
        else:
            ready_queue.extend(newly_arrived)
            p.finish_time     = time
            p.start_time      = first_start[pid]
            p.turnaround_time = p.finish_time - p.arrival
            p.waiting_time    = p.turnaround_time - p.burst

    return procs, timeline


def priority_scheduling(processes):
    """Priority Scheduling (non-preemptive, lower number = higher priority)."""
    procs     = copy.deepcopy(processes)
    done      = []
    timeline  = []
    time      = 0
    remaining = list(procs)

    while remaining:
        available = [p for p in remaining if p.arrival <= time]
        if not available:
            time = min(p.arrival for p in remaining)
            continue
        p = min(available, key=lambda x: (x.priority, x.pid))
        remaining.remove(p)
        if time < p.arrival:
            time = p.arrival
        p.start_time      = time
        p.finish_time     = time + p.burst
        p.turnaround_time = p.finish_time - p.arrival
        p.waiting_time    = p.turnaround_time - p.burst
        timeline.append((p.pid, p.start_time, p.finish_time))
        time = p.finish_time
        done.append(p)
    return done, timeline


def srtf(processes):
    """Shortest Remaining Time First (preemptive SJF)."""
    procs       = copy.deepcopy(processes)
    remaining   = {p.pid: p.burst for p in procs}
    done        = []
    timeline    = []
    finished    = set()
    first_start = {}
    last_pid    = None
    last_start  = 0

    total_burst = sum(p.burst for p in procs)
    max_time    = max(p.arrival for p in procs) + total_burst + 1

    for t in range(max_time):
        available = [p for p in procs if p.arrival <= t and p.pid not in finished]
        if not available:
            if len(finished) == len(procs):
                break
            continue

        p = min(available, key=lambda x: (remaining[x.pid], x.pid))

        if p.pid != last_pid:
            if last_pid is not None:
                timeline.append((last_pid, last_start, t))
            last_pid   = p.pid
            last_start = t

        if p.pid not in first_start:
            first_start[p.pid] = t

        remaining[p.pid] -= 1

        if remaining[p.pid] == 0:
            timeline.append((p.pid, last_start, t + 1))
            last_pid          = None
            p.finish_time     = t + 1
            p.start_time      = first_start[p.pid]
            p.turnaround_time = p.finish_time - p.arrival
            p.waiting_time    = p.turnaround_time - p.burst
            finished.add(p.pid)
            done.append(p)

    return procs, timeline


def compute_averages(procs):
    n   = len(procs)
    awt = sum(p.waiting_time    for p in procs) / n
    att = sum(p.turnaround_time for p in procs) / n
    return awt, att


COLORS = [
    "#4361EE", "#F72585", "#3A0CA3", "#7209B7",
    "#4CC9F0", "#F77F00", "#2EC4B6", "#E63946",
    "#06D6A0", "#FFB703", "#8338EC", "#FB5607"
]


class CPUSchedulerApp:
    def __init__(self, root):
        self.root        = root
        self.root.title("CPU Scheduling Simulator")
        self.root.configure(bg="#0F172A")
        self.root.geometry("1280x820")
        self.root.minsize(1100, 700)

        self.processes   = []
        self.pid_counter = 1
        self.quantum_var = tk.IntVar(value=2)
        self.algo_var    = tk.StringVar(value="FCFS")

        self._build_ui()

    def _build_ui(self):
        hdr = tk.Frame(self.root, bg="#1E293B", pady=12)
        hdr.pack(fill="x")
        tk.Label(hdr, text="⚙  CPU Scheduling Simulator",
                 font=("Courier New", 18, "bold"),
                 bg="#1E293B", fg="#38BDF8").pack(side="left", padx=20)
        tk.Label(hdr, text="COMP6697001 · Operating Systems",
                 font=("Courier New", 10),
                 bg="#1E293B", fg="#64748B").pack(side="right", padx=20)

        main = tk.Frame(self.root, bg="#0F172A")
        main.pack(fill="both", expand=True, padx=12, pady=10)

        left = tk.Frame(main, bg="#0F172A", width=340)
        left.pack(side="left", fill="y", padx=(0, 8))
        left.pack_propagate(False)

        right = tk.Frame(main, bg="#0F172A")
        right.pack(side="left", fill="both", expand=True)

        self._build_input_panel(left)
        self._build_output_panel(right)

    def _entry(self, parent, width=8):
        return tk.Entry(parent, width=width, bg="#1E293B", fg="#F1F5F9",
                        insertbackground="#38BDF8", relief="flat",
                        font=("Courier New", 10), highlightthickness=1,
                        highlightbackground="#334155", highlightcolor="#38BDF8")

    def _btn(self, parent, text, cmd, color="#38BDF8", fg="#0F172A"):
        return tk.Button(parent, text=text, command=cmd,
                         bg=color, fg=fg, font=("Courier New", 9, "bold"),
                         relief="flat", padx=8, pady=4, cursor="hand2",
                         activebackground="#7DD3FC", activeforeground="#0F172A")

    def _build_input_panel(self, parent):
        # ── Add Process card ──
        card = tk.Frame(parent, bg="#1E293B", padx=12, pady=12)
        card.pack(fill="x", pady=(0, 8))

        tk.Label(card, text="ADD PROCESS", bg="#1E293B", fg="#38BDF8",
                 font=("Courier New", 10, "bold")).grid(
                 row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        self.entries = {}
        for i, (label, key) in enumerate(
            [("Arrival Time", "arrival"),
             ("Burst Time",   "burst"),
             ("Priority (lower=higher)", "priority")], start=1
        ):
            tk.Label(card, text=label, bg="#1E293B", fg="#94A3B8",
                     font=("Courier New", 9)).grid(row=i, column=0, sticky="w", pady=3)
            e = self._entry(card, width=7)
            e.grid(row=i, column=1, sticky="e", pady=3)
            self.entries[key] = e

        btn_row = tk.Frame(card, bg="#1E293B")
        btn_row.grid(row=4, column=0, columnspan=2, pady=(10, 0), sticky="ew")
        self._btn(btn_row, "+ Add Process", self.add_process).pack(side="left")
        self._btn(btn_row, "🎲 Random", self.random_processes,
                  color="#7C3AED", fg="#F1F5F9").pack(side="left", padx=(6, 0))

        # ── Algorithm card ──
        card2 = tk.Frame(parent, bg="#1E293B", padx=12, pady=12)
        card2.pack(fill="x", pady=(0, 8))

        tk.Label(card2, text="ALGORITHM", bg="#1E293B", fg="#38BDF8",
                 font=("Courier New", 10, "bold")).pack(anchor="w", pady=(0, 6))

        for a in ["FCFS", "SJF", "Round Robin", "Priority", "SRTF"]:
            tk.Radiobutton(card2, text=a, variable=self.algo_var, value=a,
                           bg="#1E293B", fg="#CBD5E1", selectcolor="#0F172A",
                           activebackground="#1E293B", activeforeground="#38BDF8",
                           font=("Courier New", 10)).pack(anchor="w")

        rr_row = tk.Frame(card2, bg="#1E293B")
        rr_row.pack(anchor="w", pady=(4, 0))
        tk.Label(rr_row, text="Quantum:", bg="#1E293B", fg="#94A3B8",
                 font=("Courier New", 9)).pack(side="left")
        tk.Spinbox(rr_row, from_=1, to=20, textvariable=self.quantum_var,
                   width=4, bg="#0F172A", fg="#F1F5F9",
                   buttonbackground="#334155", relief="flat",
                   font=("Courier New", 10)).pack(side="left", padx=4)

        # ── Run / Clear ──
        self._btn(parent, "▶  RUN SIMULATION", self.run_simulation,
                  color="#22C55E", fg="#0F172A").pack(fill="x", pady=(0, 8))
        self._btn(parent, "🗑  Clear All", self.clear_all,
                  color="#EF4444", fg="#F1F5F9").pack(fill="x")

        # ── Process queue table ──
        card3 = tk.Frame(parent, bg="#1E293B", padx=12, pady=10)
        card3.pack(fill="both", expand=True, pady=(8, 0))

        tk.Label(card3, text="PROCESS QUEUE", bg="#1E293B", fg="#38BDF8",
                 font=("Courier New", 10, "bold")).pack(anchor="w", pady=(0, 6))

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#0F172A", foreground="#CBD5E1",
                         rowheight=22, fieldbackground="#0F172A",
                         font=("Courier New", 9))
        style.configure("Treeview.Heading", background="#1E293B",
                         foreground="#38BDF8", font=("Courier New", 9, "bold"))
        style.map("Treeview", background=[("selected", "#1D4ED8")])

        cols = ("PID", "Arrival", "Burst", "Priority")
        self.proc_tree = ttk.Treeview(card3, columns=cols,
                                       show="headings", height=10)
        for c in cols:
            self.proc_tree.heading(c, text=c)
            self.proc_tree.column(c, width=60, anchor="center")
        self.proc_tree.pack(fill="both", expand=True)

        self._btn(card3, "Remove Selected", self.remove_selected,
                  color="#334155", fg="#F1F5F9").pack(pady=(6, 0))

    def _build_output_panel(self, parent):
        nb_style = ttk.Style()
        nb_style.configure("TNotebook", background="#0F172A", borderwidth=0)
        nb_style.configure("TNotebook.Tab", background="#1E293B",
                            foreground="#94A3B8", padding=[10, 5],
                            font=("Courier New", 9, "bold"))
        nb_style.map("TNotebook.Tab",
                     background=[("selected", "#0F172A")],
                     foreground=[("selected", "#38BDF8")])

        self.nb = ttk.Notebook(parent)
        self.nb.pack(fill="both", expand=True)

        self.tab_gantt   = tk.Frame(self.nb, bg="#0F172A")
        self.tab_compare = tk.Frame(self.nb, bg="#0F172A")
        self.nb.add(self.tab_gantt,   text=" Gantt Chart & Stats ")
        self.nb.add(self.tab_compare, text=" Algorithm Comparison ")

        # ── Gantt tab ──
        self.gantt_fig, (self.ax_gantt, self.ax_stats) = plt.subplots(
            2, 1, figsize=(9, 5.5),
            gridspec_kw={"height_ratios": [1, 1.6]},
            facecolor="#0F172A"
        )
        for ax in (self.ax_gantt, self.ax_stats):
            ax.set_facecolor("#1E293B")

        self.gantt_canvas = FigureCanvasTkAgg(self.gantt_fig, master=self.tab_gantt)
        self.gantt_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        stat_frame = tk.Frame(self.tab_gantt, bg="#1E293B", padx=10, pady=8)
        stat_frame.pack(fill="x", padx=8, pady=(0, 8))

        stat_cols = ("PID", "Arrival", "Burst", "Priority",
                     "Start", "Finish", "Waiting", "Turnaround")
        self.stat_tree = ttk.Treeview(stat_frame, columns=stat_cols,
                                       show="headings", height=6)
        for c in stat_cols:
            self.stat_tree.heading(c, text=c)
            self.stat_tree.column(c, width=72, anchor="center")
        self.stat_tree.pack(fill="x")

        self.avg_label = tk.Label(stat_frame, text="", bg="#1E293B", fg="#4ADE80",
                                   font=("Courier New", 10, "bold"))
        self.avg_label.pack(anchor="w", pady=(4, 0))

        # ── Comparison tab ──
        self.cmp_fig, self.cmp_axes = plt.subplots(
            1, 2, figsize=(9, 4.5), facecolor="#0F172A"
        )
        for ax in self.cmp_axes:
            ax.set_facecolor("#1E293B")

        self.cmp_canvas = FigureCanvasTkAgg(self.cmp_fig, master=self.tab_compare)
        self.cmp_canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)

        self.cmp_label = tk.Label(self.tab_compare, text="", bg="#0F172A",
                                   fg="#94A3B8", font=("Courier New", 9),
                                   justify="left")
        self.cmp_label.pack(anchor="w", padx=12, pady=(0, 6))

    # ── Process management ────────────────────

    def add_process(self):
        try:
            arr = int(self.entries["arrival"].get())
            bst = int(self.entries["burst"].get())
            pri = int(self.entries["priority"].get())
            if bst <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Input Error",
                                 "Please enter valid integers.\nBurst time must be > 0.")
            return

        p = Process(self.pid_counter, arr, bst, pri)
        self.processes.append(p)
        self.proc_tree.insert("", "end",
                               values=(f"P{p.pid}", p.arrival, p.burst, p.priority))
        self.pid_counter += 1
        for e in self.entries.values():
            e.delete(0, "end")

    def random_processes(self):
        self.clear_all()
        for _ in range(random.randint(4, 7)):
            arr = random.randint(0, 8)
            bst = random.randint(1, 10)
            pri = random.randint(1, 5)
            p   = Process(self.pid_counter, arr, bst, pri)
            self.processes.append(p)
            self.proc_tree.insert("", "end",
                                   values=(f"P{p.pid}", p.arrival, p.burst, p.priority))
            self.pid_counter += 1

    def remove_selected(self):
        for item in self.proc_tree.selection():
            pid = int(self.proc_tree.item(item, "values")[0][1:])
            self.processes = [p for p in self.processes if p.pid != pid]
            self.proc_tree.delete(item)

    def clear_all(self):
        self.processes.clear()
        self.proc_tree.delete(*self.proc_tree.get_children())
        self.pid_counter = 1

    # ── Simulation ────────────────────────────

    def run_simulation(self):
        if not self.processes:
            messagebox.showwarning("No Processes",
                                   "Please add at least one process first.")
            return

        algo = self.algo_var.get()
        q    = self.quantum_var.get()

        dispatch = {
            "FCFS":        lambda: fcfs(self.processes),
            "SJF":         lambda: sjf(self.processes),
            "Round Robin": lambda: round_robin(self.processes, q),
            "Priority":    lambda: priority_scheduling(self.processes),
            "SRTF":        lambda: srtf(self.processes),
        }
        procs, timeline = dispatch[algo]()
        awt, att = compute_averages(procs)

        self._draw_gantt(timeline, algo, procs)
        self._draw_stats_table(procs)
        self.avg_label.config(
            text=f"  Avg Waiting Time: {awt:.2f}   |   Avg Turnaround Time: {att:.2f}"
        )
        self._draw_comparison()
        self.nb.select(0)

    # ── Drawing ───────────────────────────────

    def _draw_gantt(self, timeline, algo, procs):
        ax = self.ax_gantt
        ax.cla()
        ax.set_facecolor("#1E293B")

        # merge consecutive same-pid segments
        merged = []
        for seg in timeline:
            if merged and merged[-1][0] == seg[0] and merged[-1][2] == seg[1]:
                merged[-1] = (merged[-1][0], merged[-1][1], seg[2])
            else:
                merged.append(list(seg))

        pid_color = {}
        for i, pid in enumerate(dict.fromkeys(seg[0] for seg in timeline)):
            pid_color[pid] = COLORS[i % len(COLORS)]

        for pid, start, end in merged:
            ax.barh(0, end - start, left=start, height=0.5,
                    color=pid_color[pid], edgecolor="#0F172A", linewidth=0.5)
            ax.text((start + end) / 2, 0, f"P{pid}",
                    ha="center", va="center", color="white",
                    fontsize=8, fontweight="bold", fontfamily="monospace")

        ticks = sorted(set(t for _, s, e in merged for t in (s, e)))
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks],
                            fontsize=7, color="#94A3B8", fontfamily="monospace")
        ax.set_yticks([])
        ax.set_title(f"Gantt Chart — {algo}", color="#38BDF8",
                     fontfamily="monospace", fontsize=11, pad=8)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", colors="#475569", length=3)
        ax.set_ylim(-0.5, 0.7)

        # per-process bar chart
        ax2 = self.ax_stats
        ax2.cla()
        ax2.set_facecolor("#1E293B")

        pid_list = sorted(procs, key=lambda x: x.pid)
        pids     = [f"P{p.pid}" for p in pid_list]
        waits    = [p.waiting_time    for p in pid_list]
        turns    = [p.turnaround_time for p in pid_list]
        x        = range(len(pids))
        bar_w    = 0.35

        bars1 = ax2.bar([i - bar_w/2 for i in x], waits,  width=bar_w,
                         label="Waiting Time",    color="#4361EE", alpha=0.9)
        bars2 = ax2.bar([i + bar_w/2 for i in x], turns,  width=bar_w,
                         label="Turnaround Time", color="#F72585", alpha=0.9)

        for bars, vals in [(bars1, waits), (bars2, turns)]:
            for bar, v in zip(bars, vals):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                         str(int(v)), ha="center", va="bottom",
                         color="#94A3B8", fontsize=7, fontfamily="monospace")

        ax2.set_xticks(list(x))
        ax2.set_xticklabels(pids, fontsize=8, color="#94A3B8", fontfamily="monospace")
        ax2.tick_params(axis="y", colors="#475569")
        ax2.set_title("Per-Process Statistics", color="#38BDF8",
                      fontfamily="monospace", fontsize=10, pad=6)
        ax2.legend(facecolor="#0F172A", labelcolor="#CBD5E1",
                   fontsize=8, edgecolor="#334155")
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.spines["left"].set_color("#334155")
        ax2.spines["bottom"].set_color("#334155")

        self.gantt_fig.tight_layout(pad=1.5)
        self.gantt_canvas.draw()

    def _draw_stats_table(self, procs):
        self.stat_tree.delete(*self.stat_tree.get_children())
        for p in sorted(procs, key=lambda x: x.pid):
            self.stat_tree.insert("", "end", values=(
                f"P{p.pid}", p.arrival, p.burst, p.priority,
                p.start_time, p.finish_time,
                p.waiting_time, p.turnaround_time
            ))

    def _draw_comparison(self):
        if not self.processes:
            return
        q = self.quantum_var.get()

        results = {}
        for name, fn, kwargs in [
            ("FCFS",     fcfs,                {}),
            ("SJF",      sjf,                 {}),
            ("RR",       round_robin,         {"quantum": q}),
            ("Priority", priority_scheduling, {}),
            ("SRTF",     srtf,                {}),
        ]:
            try:
                procs, _ = fn(self.processes, **kwargs)
                results[name] = compute_averages(procs)
            except Exception:
                results[name] = (0, 0)

        algos      = list(results.keys())
        bar_colors = ["#4361EE", "#F72585", "#7209B7", "#3A0CA3", "#4CC9F0"]

        for ax, idx, title in [
            (self.cmp_axes[0], 0, "Avg Waiting Time"),
            (self.cmp_axes[1], 1, "Avg Turnaround Time"),
        ]:
            vals = [results[a][idx] for a in algos]
            ax.cla()
            ax.set_facecolor("#1E293B")
            bars = ax.bar(algos, vals, color=bar_colors, alpha=0.9, width=0.5)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                        f"{v:.2f}", ha="center", va="bottom",
                        color="#94A3B8", fontsize=8, fontfamily="monospace")
            ax.set_title(title, color="#38BDF8", fontfamily="monospace",
                         fontsize=10, pad=6)
            ax.tick_params(colors="#94A3B8", labelsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color("#334155")
            ax.spines["bottom"].set_color("#334155")
            for lbl in ax.get_xticklabels():
                lbl.set_fontfamily("monospace")
                lbl.set_color("#94A3B8")

        self.cmp_fig.tight_layout(pad=1.5)
        self.cmp_canvas.draw()

        best_awt = min(results, key=lambda a: results[a][0])
        best_att = min(results, key=lambda a: results[a][1])
        self.cmp_label.config(
            text=f"  Best Avg Waiting Time → {best_awt} ({results[best_awt][0]:.2f})"
                 f"   |   Best Avg Turnaround Time → {best_att} ({results[best_att][1]:.2f})"
        )


if __name__ == "__main__":
    root = tk.Tk()
    app  = CPUSchedulerApp(root)
    root.mainloop()