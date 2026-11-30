import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class OrdinalDiagnostics:
    """
    Не трансформер, а помощник для отчёта:
    - проверяет, что не распарсилось
    - печатает сводку
    - рисует графики
    """

    def __init__(self, ordinal_maps):
        self.ordinal_maps = ordinal_maps
        self.inv = {c: {v: k for k, v in m.items()}
                    for c, m in ordinal_maps.items()}

    def check_target(self, df, target="rent_rub"):
        print("\n" + "=" * 70)
        print(f"1) {target}")
        print("=" * 70)
        print("dtype:", df[target].dtype)
        if pd.api.types.is_numeric_dtype(df[target]):
            print(f"NaN в {target}:", df[target].isna().sum())
        else:
            bad = df.loc[pd.to_numeric(df[target], errors="coerce").isna()
                         & df[target].notna(), target]
            print(f"нечисловых значений: {len(bad)}")
            print(bad.value_counts().head(30).to_string())

    def check_ordinals(self, df):
        print("\n" + "=" * 70)
        print("2) порядковые признаки — нераспознанные уровни")
        print("=" * 70)
        for c, m in self.ordinal_maps.items():
            if c not in df.columns:
                print(f"\n{c}: колонки нет в df")
                continue
            oc = f"{c}_ord"
            s = df[c].astype("string").str.strip().str.lower()
            unknown = sorted(set(s.dropna().unique()) - set(m))
            lost_mask = df[oc].isna() & s.notna()
            lost_n = int(lost_mask.sum())

            print(f"\n--- {c} -> {oc} ---")
            print(f"  словарь: {sorted(m.keys())}")
            print(f"  факт:    {sorted(s.dropna().unique().tolist())}")
            if unknown:
                print(f"  ❌ НЕ В СЛОВАРЕ ({len(unknown)}): {unknown}")
                print(f"  потеряно строк: {lost_n}")
                print(s[lost_mask].value_counts().head(20).to_string())
                print(df.loc[lost_mask, [c, "rent_rub"]].head(10).to_string())
            else:
                print("  ✓ все уровни покрыты словарём")
                if lost_n:
                    print(f"  но {lost_n} строк с пустым исходником")

    def summary_ord(self, df):
        print("\n" + "=" * 70)
        print("3) сводка по *_ord: сколько NaN и откуда")
        print("=" * 70)
        for c in self.ordinal_maps:
            oc = f"{c}_ord"
            if oc not in df.columns:
                continue
            base = df[c].astype("string").str.strip().str.lower()
            n_src_na = int(base.isna().sum())
            n_out_na = int(df[oc].isna().sum())
            n_lost = n_out_na - n_src_na
            print(f"{oc:16s}  total={len(df):5d}  "
                  f"src_NaN={n_src_na:5d}  ord_NaN={n_out_na:5d}  "
                  f"lost={n_lost:5d}" + ("  ❌" if n_lost > 0 else "  ✓"))

    def plot_ordinals(self, df):
        ord_cols = [f"{c}_ord" for c in self.ordinal_maps
                    if f"{c}_ord" in df.columns]
        n = len(ord_cols)
        if n == 0:
            return
        fig, axes = plt.subplots(n, 2, figsize=(12, 3 * n), squeeze=False)
        for i, oc in enumerate(ord_cols):
            base = oc[:-4]
            labels_map = self.inv.get(base, {})

            vc = df[oc].value_counts(dropna=False).sort_index()
            ticks = [f"{k} ({labels_map.get(k, '?')})" if pd.notna(k) else "NaN"
                     for k in vc.index]
            axes[i, 0].bar(range(len(vc)), vc.values,
                           color="#3b82f6", edgecolor="white")
            axes[i, 0].set_xticks(range(len(vc)))
            axes[i, 0].set_xticklabels(ticks, fontsize=8)
            axes[i, 0].set_title(f"{oc}: count")
            axes[i, 0].set_ylabel("n")

            g = df.dropna(subset=[oc]).groupby(oc)["rent_rub"].mean().sort_index()
            ticks2 = [f"{k} ({labels_map.get(k, '?')})" for k in g.index]
            axes[i, 1].bar(range(len(g)), g.values,
                           color="#22c55e", edgecolor="white")
            axes[i, 1].set_xticks(range(len(g)))
            axes[i, 1].set_xticklabels(ticks2, fontsize=8)
            axes[i, 1].set_title(f"{oc}: mean rent_rub")
            axes[i, 1].set_ylabel("₽")

        plt.suptitle("Порядковые признаки: частоты и средний rent_rub", y=1.01)
        plt.tight_layout()
        plt.show()

    def summary_table(self, df):
        print("\nзначения и NaN по *_ord:")
        for c in self.ordinal_maps:
            oc = f"{c}_ord"
            if oc in df.columns:
                print(f"  {oc:16s} values={sorted(df[oc].dropna().unique().tolist())}  "
                      f"NaN={df[oc].isna().sum()}")

        print("\nсредний rent_rub по уровням:")
        for c in self.ordinal_maps:
            oc = f"{c}_ord"
            if oc not in df.columns:
                continue
            g = (df.dropna(subset=[oc]).groupby(oc)["rent_rub"]
                   .agg(n="count", mean="mean", median="median").round(1))
            g.index = [f"{i} ({self.inv.get(c, {}).get(i, '?')})" for i in g.index]
            print(f"\n--- {oc} ---")
            print(g.to_string())