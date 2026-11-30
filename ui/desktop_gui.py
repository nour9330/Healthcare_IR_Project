"""
Desktop GUI for the PySpark Information Retrieval Project.
Run from the project root:
    python ui/desktop_gui.py

Uses the existing project modules; it does not contain precomputed results.
"""

import json
import re
import sys
import threading
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Project paths
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
SRC_FOLDER = PROJECT_FOLDER / "src"
OUTPUT_FOLDER = PROJECT_FOLDER / "outputs"
OUTPUT_FOLDER.mkdir(exist_ok=True)

if str(SRC_FOLDER) not in sys.path:
    sys.path.insert(0, str(SRC_FOLDER))

from positional_index import build_positional_index
from term_statistics import run_term_statistics
from tfidf_normalization import run_tfidf_normalization
from phrase_queries import phrase_search
from similarity_ranking import run_similarity_ranking
from boolean_queries import run_boolean_queries


# ---------- Theme ----------
BG = "#F6F3EE"          # warm cream
PANEL = "#FFFFFF"
SIDEBAR = "#65558F"      # muted purple
SIDEBAR_DARK = "#514373"
ACCENT = "#B9785D"       # terracotta
ACCENT_LIGHT = "#F2E2DA"
TEXT = "#302D35"
MUTED = "#77717D"
BORDER = "#E5DFE8"
GREEN = "#668574"


class IRDesktopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Information Retrieval | Desktop Application")
        self.root.geometry("1420x850")
        self.root.minsize(1100, 700)
        self.root.configure(bg=BG)

        self.dataset_folder = None
        self.dataset_rows = []
        self.positional_index = None
        self.stats = None
        self.tfidf = None
        self.phrase_results = {}
        self.similarity_results = {}
        self.boolean_results = {}

        self._configure_styles()
        self._build_layout()

    def _configure_styles(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 10))
        style.configure("Title.TLabel", background=BG, foreground=TEXT,
                        font=("Segoe UI", 21, "bold"))
        style.configure("SubTitle.TLabel", background=BG, foreground=MUTED,
                        font=("Segoe UI", 10))
        style.configure("CardTitle.TLabel", background=PANEL, foreground=TEXT,
                        font=("Segoe UI", 12, "bold"))
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 8))
        style.configure("Accent.TButton", background=ACCENT, foreground="white",
                        font=("Segoe UI", 10, "bold"), padding=(14, 9))
        style.map("Accent.TButton",
                  background=[("active", "#A9674E"), ("disabled", "#C9B9B1")],
                  foreground=[("disabled", "#F7F4F1")])
        style.configure("Sidebar.TButton", background=SIDEBAR, foreground="white",
                        anchor="w", padding=(14, 11), font=("Segoe UI", 10, "bold"))
        style.map("Sidebar.TButton", background=[("active", SIDEBAR_DARK)])
        style.configure("Treeview", background="white", fieldbackground="white",
                        foreground=TEXT, rowheight=27, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", background="#EEE9F2", foreground=TEXT,
                        font=("Segoe UI", 9, "bold"), padding=7)
        style.map("Treeview", background=[("selected", "#E9D9D0")],
                  foreground=[("selected", TEXT)])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(14, 8), font=("Segoe UI", 9, "bold"))
        style.map("TNotebook.Tab", background=[("selected", PANEL)],
                  foreground=[("selected", SIDEBAR)])

    def _build_layout(self):
        shell = tk.Frame(self.root, bg=BG)
        shell.pack(fill="both", expand=True)

        sidebar = tk.Frame(shell, bg=SIDEBAR, width=225)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="IR PROJECT", bg=SIDEBAR, fg="white",
                 font=("Segoe UI", 18, "bold")).pack(anchor="w", padx=20, pady=(27, 2))
        tk.Label(sidebar, text="PySpark Information Retrieval", bg=SIDEBAR,
                 fg="#E8E1F0", font=("Segoe UI", 9), wraplength=185,
                 justify="left").pack(anchor="w", padx=20, pady=(0, 28))

        for label, tab_index in [
            ("Dashboard & Dataset", 0),
            ("Positional Index", 1),
            ("TF / DF / IDF", 2),
            ("TF-IDF & Normalization", 3),
            ("Query Processing", 4),
            ("Similarity & Ranking", 5),
        ]:
            ttk.Button(sidebar, text=label, style="Sidebar.TButton",
                       command=lambda i=tab_index: self.notebook.select(i)).pack(
                           fill="x", padx=12, pady=4)

        tk.Label(sidebar, text="PROJECT WORKSPACE", bg=SIDEBAR, fg="#D8CFE5",
                 font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=20, pady=(35, 5))
        tk.Label(sidebar, text="Results are generated from\nthe imported TXT files.",
                 bg=SIDEBAR, fg="white", font=("Segoe UI", 9),
                 justify="left").pack(anchor="w", padx=20)

        main = tk.Frame(shell, bg=BG)
        main.pack(side="left", fill="both", expand=True, padx=24, pady=20)

        header = tk.Frame(main, bg=BG)
        header.pack(fill="x", pady=(0, 15))
        tk.Label(header, text="Information Retrieval System", bg=BG, fg=TEXT,
                 font=("Segoe UI", 22, "bold")).pack(anchor="w")
        tk.Label(header, text="Import a document collection, build the index, and explore retrieval results.",
                 bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(anchor="w", pady=(3, 0))

        self.notebook = ttk.Notebook(main)
        self.notebook.pack(fill="both", expand=True)

        self.dashboard_tab = ttk.Frame(self.notebook, padding=15)
        self.index_tab = ttk.Frame(self.notebook, padding=12)
        self.stats_tab = ttk.Frame(self.notebook, padding=12)
        self.tfidf_tab = ttk.Frame(self.notebook, padding=12)
        self.query_tab = ttk.Frame(self.notebook, padding=15)
        self.sim_tab = ttk.Frame(self.notebook, padding=12)

        self.notebook.add(self.dashboard_tab, text="Dashboard")
        self.notebook.add(self.index_tab, text="Positional Index")
        self.notebook.add(self.stats_tab, text="TF / DF / IDF")
        self.notebook.add(self.tfidf_tab, text="TF-IDF")
        self.notebook.add(self.query_tab, text="Query Processing")
        self.notebook.add(self.sim_tab, text="Similarity & Ranking")

        self._build_dashboard()
        self._build_index_tab()
        self._build_stats_tab()
        self._build_tfidf_tab()
        self._build_query_tab()
        self._build_similarity_tab()

    def _card(self, parent):
        frame = ttk.Frame(parent, style="Card.TFrame", padding=13)
        return frame

    def _build_dashboard(self):
        controls = self._card(self.dashboard_tab)
        controls.pack(fill="x", pady=(0, 12))

        ttk.Label(controls, text="Dataset Import", style="CardTitle.TLabel").pack(anchor="w")
        row = ttk.Frame(controls, style="Card.TFrame")
        row.pack(fill="x", pady=(10, 5))
        ttk.Button(row, text="Import Dataset Folder", style="Accent.TButton",
                   command=self.import_dataset).pack(side="left")
        ttk.Button(row, text="Build Index & Process Dataset", style="Accent.TButton",
                   command=self.process_dataset).pack(side="left", padx=10)
        self.folder_label = tk.Label(controls, text="No dataset selected",
                                     bg=PANEL, fg=MUTED, font=("Segoe UI", 9))
        self.folder_label.pack(anchor="w", pady=(5, 0))
        self.dataset_count = tk.Label(controls, text="TXT documents: 0",
                                      bg=PANEL, fg=SIDEBAR, font=("Segoe UI", 10, "bold"))
        self.dataset_count.pack(anchor="w", pady=(5, 0))

        preview = self._card(self.dashboard_tab)
        preview.pack(fill="both", expand=True, pady=(0, 12))
        ttk.Label(preview, text="Assigned Dataset Preview", style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(preview, text="This table appears after importing a folder and shows the actual text in each TXT file.",
                  background=PANEL, foreground=MUTED).pack(anchor="w", pady=(3, 8))
        self.dataset_table = self._make_table(preview, ("File", "Exact document text", "Word count"),
                                              (130, 850, 110), height=11)

        log_card = self._card(self.dashboard_tab)
        log_card.pack(fill="x")
        ttk.Label(log_card, text="Processing Status", style="CardTitle.TLabel").pack(anchor="w")
        self.status_text = tk.Text(log_card, height=5, wrap="word", bg="#FBFAF8",
                                   fg=TEXT, relief="flat", font=("Consolas", 9))
        self.status_text.pack(fill="x", pady=(7, 0))
        self._log("Choose a folder containing .txt documents to begin.")

    def _make_table(self, parent, columns, widths=None, height=12):
        holder = ttk.Frame(parent, style="Card.TFrame")
        holder.pack(fill="both", expand=True)
        tree = ttk.Treeview(holder, columns=columns, show="headings", height=height)
        for i, col in enumerate(columns):
            tree.heading(col, text=col)
            width = widths[i] if widths else 150
            tree.column(col, width=width, minwidth=70, anchor="w", stretch=True)
        yscroll = ttk.Scrollbar(holder, orient="vertical", command=tree.yview)
        xscroll = ttk.Scrollbar(holder, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=yscroll.set, xscrollcommand=xscroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")
        holder.rowconfigure(0, weight=1)
        holder.columnconfigure(0, weight=1)
        return tree

    def _set_table_columns(self, tree, columns):
        tree.delete(*tree.get_children())
        tree["columns"] = columns
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=115 if col != "Term" else 210,
                        minwidth=70, anchor="center" if col != "Term" else "w",
                        stretch=True)

    def _fill_table(self, tree, rows):
        tree.delete(*tree.get_children())
        for row in rows:
            tree.insert("", "end", values=tuple(self._display(v) for v in row))

    def _display(self, value):
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    def _log(self, message):
        if hasattr(self, "status_text"):
            self.status_text.insert("end", message + "\n")
            self.status_text.see("end")

    def import_dataset(self):
        folder = filedialog.askdirectory(title="Select folder containing TXT documents")
        if not folder:
            return
        path = Path(folder)
        def natural_sort_key(file_path):return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", file_path.name)
    ]

        files = sorted(path.glob("*.txt"), key=natural_sort_key)
       # files = sorted(path.glob("*.txt"), key=lambda p: p.name.lower())
        if not files:
            messagebox.showwarning("No TXT files", "The selected folder does not contain .txt files.")
            return

        self.dataset_folder = path
        self.dataset_rows = []
        for file_path in files:
            try:
                text = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                messagebox.showerror("File error", f"Could not read {file_path.name}:\n{exc}")
                return
            self.dataset_rows.append((file_path.stem, text, len(text.split())))

        self.folder_label.config(text=str(path), fg=TEXT)
        self.dataset_count.config(text=f"TXT documents: {len(files)}")
        self._fill_table(self.dataset_table, self.dataset_rows)
        self._log(f"Imported {len(files)} TXT document(s) from: {path}")
        self._log("Dataset preview updated. Click Build Index & Process Dataset.")

        # Clear old results so the GUI never shows results from a previous dataset.
        self._clear_results()

    def _clear_results(self):
        self.positional_index = self.stats = self.tfidf = None
        self.phrase_results = {}
        self.similarity_results = {}
        self.boolean_results = {}
        for tree in [self.index_table, self.raw_tf_table, self.df_table,
                     self.weighted_tf_table, self.tfidf_table,
                     self.norm_table, self.length_table, self.query_result_table,
                     self.similarity_table]:
            self._fill_table(tree, [])

    def process_dataset(self):
        if not self.dataset_folder:
            messagebox.showinfo("Import dataset", "Please import a folder containing TXT files first.")
            return
        self._log("Starting PySpark and retrieval pipeline...")
        threading.Thread(target=self._process_worker, daemon=True).start()

    def _process_worker(self):
        try:
            # A. Check selected dataset folder
            print("DATASET FOLDER:", self.dataset_folder)
            print("FOLDER EXISTS:", self.dataset_folder.exists())
            print("TXT FILES:", list(self.dataset_folder.glob("*.txt")))

            # B. Build positional index
            index = build_positional_index(self.dataset_folder)

            # C. Calculate TF, DF and IDF
            stats = run_term_statistics(
                positional_index=index,
                dataset_folder=self.dataset_folder,
                show=False
            )

            # D. Calculate TF-IDF
            stats_file = OUTPUT_FOLDER / "term_statistics.json"
            tfidf = run_tfidf_normalization(
                input_file=stats_file,
                show=False
            )

            # E. Store results
            self.positional_index = index
            self.stats = stats
            self.tfidf = tfidf  
            print("\n========== DATASET CHECK ==========")

            print("Dataset folder:", self.dataset_folder)

            print("Positional Index documents:",
                   sorted({
          doc_id
          for postings in index.values()
          for doc_id in postings
                            }))
            
            print("Statistics file:", stats_file.resolve())

            print("Statistics N:", stats["N"])
            print("Statistics documents:", stats["doc_ids"])

            print("TF-IDF N:", tfidf["N"])
            print("TF-IDF documents:", tfidf["doc_ids"])

            print("Sample terms:", list(index.keys())[:10])

            print("===================================\n")
            
            
            
            # F. Phrase queries
            phrase_queries = ["patient care", "medical research"]

            phrase_results = {
                phrase: phrase_search(
                    phrase,
                    positional_index=index
                )
                for phrase in phrase_queries
            }

            # G. Similarity ranking
            similarity_results = run_similarity_ranking(
                queries=phrase_queries,
                tfidf_data=tfidf,
                positional_index=index,
                show=False
            )

            # H. Boolean queries
            boolean_queries = [
                "patient care AND medical research",
                "patient care AND NOT medical research"
            ]

            boolean_results = run_boolean_queries(
                queries=boolean_queries,
                positional_index=index,
                tfidf_data=tfidf,
                show=False
            )

            self.phrase_results = phrase_results
            self.similarity_results = similarity_results
            self.boolean_results = boolean_results

            self.root.after(0, self._show_pipeline_results)

        except Exception:
            error_text = traceback.format_exc()
            self.root.after(
                0,
                lambda: self._pipeline_failed(error_text)
            )

    def _pipeline_failed(self, error_text):
        self._log("PROCESSING FAILED:")
        self._log(error_text)

        messagebox.showerror(
            "Processing Error",
            error_text
        )

    def _show_pipeline_results(self):
        self._populate_index()
        self._populate_statistics()
        self._populate_tfidf()
        self._populate_similarity()
        self._log("Pipeline completed successfully.")
        self._log("Positional Index, TF/DF/IDF, TF-IDF, phrase queries, similarity and Boolean queries are ready.")
        messagebox.showinfo("Completed", "Dataset processing completed successfully.")

    # def _populate_index(self):
    #     rows = []
    #     for term in sorted(self.positional_index):
    #         for doc_id, positions in self.positional_index[term].items():
    #             rows.append((term, doc_id, ", ".join(map(str, positions))))
    #     self._fill_table(self.index_table, rows)
    def _populate_index(self):
        rows = []

        for term in sorted(self.positional_index):
            postings = self.positional_index[term]

            documents_positions = ", ".join(
                f"{doc_id}: {positions}"
                for doc_id, positions in postings.items()
            )

            rows.append((term, documents_positions))

        self._fill_table(self.index_table, rows)

    def _populate_statistics(self):
        terms_data = self.stats.get("terms", {})
        doc_ids = self.stats.get("doc_ids", [])
        self._set_table_columns(self.raw_tf_table, ("Term", *doc_ids))
        raw_rows, df_rows = [], []
        for term in sorted(terms_data):
            item = terms_data[term]
            raw = item.get("raw_tf", {})
            raw_rows.append((term, *[raw.get(doc, 0) for doc in doc_ids]))
            df_rows.append((term, item.get("df", 0), item.get("idf", 0.0)))
        self._fill_table(self.raw_tf_table, raw_rows)
        self._fill_table(self.df_table, df_rows)

    def _populate_tfidf(self):
        doc_ids = self.tfidf.get("doc_ids", [])
        weighted = self.tfidf.get("weighted_tf", {})
        tfidf = self.tfidf.get("tfidf", {})
        normalized = self.tfidf.get("normalized_tfidf", {})
        lengths = self.tfidf.get("l2_norms", {})

        matrix_columns = ("Term", *doc_ids)
        self._set_table_columns(self.weighted_tf_table, matrix_columns)
        self._set_table_columns(self.tfidf_table, matrix_columns)
        self._set_table_columns(self.norm_table, matrix_columns)

        self._fill_table(self.weighted_tf_table, [
            (term, *[weighted.get(term, {}).get(doc, 0) for doc in doc_ids])
            for term in sorted(weighted)
        ])
        self._fill_table(self.tfidf_table, [
            (term, *[tfidf.get(term, {}).get(doc, 0) for doc in doc_ids])
            for term in sorted(tfidf)
        ])
        self._fill_table(self.norm_table, [
            (term, *[normalized.get(term, {}).get(doc, 0) for doc in doc_ids])
            for term in sorted(normalized)
        ])
        self._fill_table(self.length_table, [
            (doc, lengths.get(doc, 0)) for doc in doc_ids
        ])
      
    def _build_index_tab(self):
        card = self._card(self.index_tab)
        card.pack(fill="both", expand=True)

        ttk.Label(
            card,
            text="Positional Index",
            style="CardTitle.TLabel"
        ).pack(anchor="w", pady=(0, 9))

        self.index_table = self._make_table(
            card,
            ("Term", "Document IDs & Token Positions"),
            (250, 1050),
            height=23
        )

    def _build_stats_tab(self):
        top = self._card(self.stats_tab)
        top.pack(fill="both", expand=True, pady=(0, 10))
        ttk.Label(top, text="Raw Term Frequency (TF) Matrix", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 8))
        tf_columns = ("Term",) + tuple(f"d{i}" for i in range(1, 11))
        self.raw_tf_table = self._make_table(top, tf_columns, height=10)

        bottom = self._card(self.stats_tab)
        bottom.pack(fill="both", expand=True)
        ttk.Label(bottom, text="Document Frequency (DF) & Inverse Document Frequency (IDF)",
                  style="CardTitle.TLabel").pack(anchor="w", pady=(0, 8))
        self.df_table = self._make_table(bottom, ("Term", "DF", "IDF"), (350, 180, 180), height=9)

    def _build_tfidf_tab(self):
        self.tfidf_notebook = ttk.Notebook(self.tfidf_tab)
        self.tfidf_notebook.pack(fill="both", expand=True)

        self.weighted_tab = ttk.Frame(self.tfidf_notebook, padding=10)
        self.matrix_tab = ttk.Frame(self.tfidf_notebook, padding=10)
        self.length_tab = ttk.Frame(self.tfidf_notebook, padding=10)
        self.normalized_tab = ttk.Frame(self.tfidf_notebook, padding=10)

        self.tfidf_notebook.add(self.weighted_tab, text="Weighted TF")
        self.tfidf_notebook.add(self.matrix_tab, text="TF-IDF Matrix")
        self.tfidf_notebook.add(self.length_tab, text="Vector Lengths")
        self.tfidf_notebook.add(self.normalized_tab, text="Normalized TF-IDF")

        cols = ("Term",) + tuple(f"d{i}" for i in range(1, 11))
        for tab, title in [
            (self.weighted_tab, "Weighted TF = 1 + log10(TF)"),
            (self.matrix_tab, "TF-IDF Matrix"),
            (self.length_tab, "Document Vector Lengths"),
            (self.normalized_tab, "Normalized TF-IDF Matrix"),
        ]:
            ttk.Label(tab, text=title, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))

        self.weighted_tf_table = self._make_table(self.weighted_tab, cols, height=22)
        self.tfidf_table = self._make_table(self.matrix_tab, cols, height=22)
        self.length_table = self._make_table(self.length_tab, ("Document ID", "Vector Length"),
                                             (250, 250), height=22)
        self.norm_table = self._make_table(self.normalized_tab, cols, height=22)

    def _build_query_tab(self):
        card = self._card(self.query_tab)
        card.pack(fill="x", pady=(0, 12))
        ttk.Label(card, text="Query Processing", style="CardTitle.TLabel").pack(anchor="w")

        controls = ttk.Frame(card, style="Card.TFrame")
        controls.pack(fill="x", pady=(10, 0))
        ttk.Label(controls, text="Query type:", background=PANEL).pack(side="left")
        self.query_type = tk.StringVar(value="Phrase Search")
        self.query_type_combo = ttk.Combobox(
            controls, textvariable=self.query_type, state="readonly", width=22,
            values=["Term Search", "Phrase Search", "Boolean AND", "Boolean AND NOT"]
        )
        self.query_type_combo.pack(side="left", padx=8)
        ttk.Label(controls, text="Query:", background=PANEL).pack(side="left", padx=(15, 5))
        self.query_entry = ttk.Entry(controls, width=42)
        self.query_entry.pack(side="left", padx=4)
        self.query_entry.insert(0, "patient care")
        ttk.Button(controls, text="Search", style="Accent.TButton",
                   command=self.execute_query).pack(side="left", padx=10)

        quick = ttk.Frame(card, style="Card.TFrame")
        quick.pack(fill="x", pady=(10, 0))
        ttk.Button(quick, text="patient care",
                   command=lambda: self._set_query("Phrase Search", "patient care")).pack(side="left")
        ttk.Button(quick, text="medical research",
                   command=lambda: self._set_query("Phrase Search", "medical research")).pack(side="left", padx=6)
        ttk.Button(quick, text="AND",
                   command=lambda: self._set_query("Boolean AND", "patient care AND medical research")).pack(side="left", padx=6)
        ttk.Button(quick, text="AND NOT",
                   command=lambda: self._set_query("Boolean AND NOT", "patient care AND NOT medical research")).pack(side="left")

        results = self._card(self.query_tab)
        results.pack(fill="both", expand=True)
        ttk.Label(results, text="Matching Documents / Query Results",
                  style="CardTitle.TLabel").pack(anchor="w", pady=(0, 8))
        self.query_result_table = self._make_table(results,
                      ("Section", "Term / Document", "Value", "Details"),
                      (220, 250, 220, 500),
                     height=19)                        

    def _set_query(self, query_type, query):
        self.query_type.set(query_type)
        self.query_entry.delete(0, "end")
        self.query_entry.insert(0, query)

    def execute_query(self):
        if self.positional_index is None or self.tfidf is None:
            messagebox.showinfo("Build index first", "Import a dataset and build the index first.")
            return
        query = self.query_entry.get().strip()
        if not query:
            messagebox.showwarning("Empty query", "Enter a query first.")
            return

        # mode = self.query_type.get()
        # if mode != "Term Search":
        #  self._set_table_columns(
        #    self.query_result_table,
        #     ("Document / Result", "Details"))
        # rows = []
        mode = self.query_type.get() 
        rows = []
        if mode == "Term Search" or mode == "Phrase Search":
            self._set_table_columns(
                self.query_result_table,
                ("Document ID", "Position(s)")
            )
        else:
            self._set_table_columns(
                self.query_result_table,
                ("Section", "Term / Document", "Value", "Details")
            )


        try:
            # if mode == "Term Search":
            #     term = query.lower()
            #     matches = self.positional_index.get(term, {})
            #     for doc_id, positions in matches.items():
            #         rows.append((doc_id, f"Term: {term} | Positions: {positions}"))
            #     if not rows:
            #         rows.append(("No matches", f"No document contains '{term}'."))
            if mode == "Term Search":
             term = query.lower()
             matches = self.positional_index.get(term, {})

             # Change table columns for Term Search
             self._set_table_columns(
                  self.query_result_table,
                ("Document ID", "Position(s)")
                                    )

             for doc_id, positions in matches.items():
                 rows.append((doc_id, positions))

             if not rows:
                  rows.append(("No matches", "-"))

            elif mode == "Phrase Search":
                matches = phrase_search(query, positional_index=self.positional_index)
                for doc_id, info in matches.items():
                    rows.append((doc_id,
                                 f"Starting positions: {info['starting_positions']} | "
                                 f"Token ranges: {info['token_ranges']}"))
                if not rows:
                    rows.append(("No matches", "No document contains this exact contiguous phrase."))

                sim = run_similarity_ranking(
                    queries=[query], tfidf_data=self.tfidf,
                    positional_index=self.positional_index, show=False
                )
                self._display_generic_result(sim, self.similarity_table)

            elif mode in ("Boolean AND", "Boolean AND NOT"):
                if mode == "Boolean AND" and " AND " not in query:
                    raise ValueError("Use the format: phrase one AND phrase two")
                if mode == "Boolean AND NOT" and " AND NOT " not in query:
                    raise ValueError("Use the format: phrase one AND NOT phrase two")
                result = run_boolean_queries(
                    queries=[query], positional_index=self.positional_index,
                    tfidf_data=self.tfidf, show=False
                )
                rows = self._generic_rows(result)
                self._display_generic_result(result, self.similarity_table)

            self._fill_table(self.query_result_table, rows)
            self.notebook.select(self.query_tab)

        except Exception as exc:
            messagebox.showerror("Query error", str(exc))

    # def _build_similarity_tab(self):
    #     card = self._card(self.sim_tab)
    #     card.pack(fill="both", expand=True)
    #     ttk.Label(card, text="Similarity Scores & Ranking", style="CardTitle.TLabel").pack(anchor="w", pady=(0, 8))
    #     ttk.Label(card, text="The assigned phrase and Boolean query results are generated during processing.",
    #               background=PANEL, foreground=MUTED).pack(anchor="w", pady=(0, 8))
    #     self.similarity_table = self._make_table(
    #         card, ("Query / Result", "Details"), (300, 900), height=24
    #     )
    def _build_similarity_tab(self):
      card = self._card(self.sim_tab)
      card.pack(fill="both", expand=True)

      ttk.Label(
        card,
        text="Similarity Scores & Ranking",
        style="CardTitle.TLabel"
             ).pack(anchor="w", pady=(0, 8))
      ttk.Label(
        card,
        text="Query vector, matched documents, similarity scores and ranking.",
        background=PANEL,
        foreground=MUTED
    ).pack(anchor="w", pady=(0, 8))
      self.similarity_table = self._make_table(
        card,
        ("Section", "Term / Document", "Value", "Details"),
        (220, 250, 220, 500),
        height=24
    )

    def _generic_rows(self, data):
        rows = []  
        if not isinstance(data, dict):
               return [("Result", "", "", self._display(data))]
        
        queries = data.get("queries", {})
        if not queries:
             return [("Result", "", "", self._display(data))]
        for query, result in queries.items():
             rows.append(("QUERY", query, "", "")) 
             
             # Query vector length
             query_length = result.get("query_length", 0)

             rows.append((
            "Query Vector Length",
            "",
            f"{query_length:.6f}",
            ""
        ))  # Boolean clauses
        for clause in result.get("clauses", []):
            operator = clause.get("operator")
            phrase = clause.get("phrase", "")
            matched = clause.get("matched_documents", [])

            clause_name = (
                f'{operator} "{phrase}"'
                if operator
                else f'"{phrase}"'
            )

            rows.append((
                "Boolean Clause",
                clause_name,
                "",
                ", ".join(matched) if matched else "No matches"
            ))

        # Query vector terms
        query_vector = result.get("query_vector", {})

        if query_vector:
            rows.append((
                "QUERY TERMS",
                "Term",
                "Weighted TF",
                "TF-IDF | Normalized"
            ))

            for term, values in query_vector.items():
                rows.append((
                    "Query Term",
                    term,
                    f"{values.get('weighted_tf', 0):.4f}",
                    f"{values.get('tfidf', 0):.4f} | "
                    f"{values.get('normalized', 0):.4f}"
                ))

        # Matched documents and similarity ranking
        ranking = result.get("ranking", [])

        if ranking:
            rows.append((
                "MATCHED DOCUMENTS",
                "Document ID",
                "Similarity",
                "Rank"
            ))

            for item in ranking:
                rows.append((
                    "Matched Document",
                    item.get("doc_id", ""),
                    f"{item.get('similarity', 0):.4f}",
                    item.get("rank", "")
                ))

            ranking_order = " > ".join(
                item.get("doc_id", "")
                for item in ranking
            )

            rows.append((
                "Ranking",
                ranking_order,
                "",
                "Highest similarity first"
            ))

        else:
            rows.append((
                "Matched Documents",
                "None",
                "",
                "No documents matched"
            ))

        rows.append(("", "", "", ""))
        
        return rows
             




        # if isinstance(data, dict):
        #     for key, value in data.items():
        #         rows.append((key, self._display(value)))
        # elif isinstance(data, list):
        #     for i, value in enumerate(data, 1):
        #         rows.append((str(i), self._display(value)))
        # else:
        #     rows.append(("Result", self._display(data)))
        # return rows

    def _display_generic_result(self, data, tree):
       self._fill_table(tree, self._generic_rows(data))

    # def _populate_similarity(self):
    #     rows = []
    #     rows.append(("Phrase Search Results", ""))
    #     for phrase, matches in self.phrase_results.items():
    #         rows.append((f'Phrase: "{phrase}"', self._display(matches)))

    #     rows.append(("Phrase Similarity & Ranking", ""))
    #     if isinstance(self.similarity_results, dict):
    #         rows.extend(self._generic_rows(self.similarity_results))

    #     rows.append(("Boolean Query Results & Ranking", ""))
    #     if isinstance(self.boolean_results, dict):
    #         rows.extend(self._generic_rows(self.boolean_results))

    #     self._fill_table(self.similarity_table, rows)
       def _populate_similarity(self):
        rows = []

        # Phrase search results
        rows.append(("PHRASE SEARCH", "", "", ""))

        for phrase, matches in self.phrase_results.items():
            rows.append(("Phrase", phrase, "", ""))

            if matches:
                for doc_id, info in matches.items():
                    rows.append((
                        "Matched Document",
                        doc_id,
                        "",
                        self._display(info)
                    ))
            else:
                rows.append((
                    "No matches",
                    "",
                    "",
                    "No document contains this phrase"
                ))

        rows.append(("", "", "", ""))

        # Similarity results
        rows.append(("PHRASE SIMILARITY & RANKING", "", "", ""))

        rows.extend(
            self._generic_rows(self.similarity_results)
        )

        rows.append(("", "", "", ""))

        # Boolean results
        rows.append(("BOOLEAN QUERY RESULTS", "", "", ""))

        rows.extend(
            self._generic_rows(self.boolean_results)
        )

        self._fill_table(self.similarity_table, rows)

if __name__ == "__main__":
    root = tk.Tk()
    app = IRDesktopApp(root)
    root.mainloop()
