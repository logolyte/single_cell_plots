# Plotting functions for single-cell data, re-exported so they can be called as single_cell_plots.<function>
from single_cell_plots.qc import (
    plot_total_counts_histogram,
    plot_n_genes_histogram,
    plot_mitochondrial_histogram,
    plot_total_counts_vs_n_genes_scatter,
    qc_plots,
    plot_total_counts_violin,
    plot_n_genes_violin,
    plot_mitochondrial_violin,
    plot_total_counts_vs_n_genes_scatter_grid,
    qc_plots_sample,
    qc_plots_compare,
)
from single_cell_plots.plots import (
    compare_gene_counts,
    plot_stacked_proportions,
    plot_embedding,
    plot_violin,
    plot_binned_gene_trends,
)
