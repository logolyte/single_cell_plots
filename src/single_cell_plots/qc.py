import matplotlib
from matplotlib import pyplot
import numpy
import pandas
import scanpy
import seaborn

# Quality-control plots for single-cell data: count, gene and mitochondrial distributions per dataset or sample

def _combine_qc_metrics(adatas, labels):
    metrics_list = []
    for adata, label in zip(adatas, labels):
        dataframe = pandas.DataFrame({
            "total_counts": adata.obs["total_counts"],
            "n_genes_by_counts": adata.obs["n_genes_by_counts"],
            "pct_counts_mitochondrial": adata.obs["pct_counts_mitochondrial"],
            "Dataset": label
        })
        metrics_list.append(dataframe)

    return pandas.concat(metrics_list, ignore_index=True)

def plot_total_counts_histogram(adata, labels=None, max_quantile=0.99, return_figure=False):
    if isinstance(adata, (list, tuple)):
        metrics_combined = _combine_qc_metrics(adata, labels)
        total_counts_pmax = numpy.quantile(metrics_combined["total_counts"], max_quantile)
        figure, axis = matplotlib.pyplot.subplots(figsize=(8, 4))
        seaborn.histplot(
            data=metrics_combined[metrics_combined["total_counts"] < total_counts_pmax],
            x="total_counts",
            hue="Dataset",
            bins=100,
            kde=True,
            alpha=0.5,
            ax=axis
        )
        axis.grid(True)
        axis.set_xlabel("Total counts")
        matplotlib.pyplot.show()
    else:
        total_counts_pmax = numpy.quantile(adata.obs["total_counts"], max_quantile)
        total_counts_histogram = seaborn.displot(adata.obs["total_counts"][adata.obs["total_counts"] < total_counts_pmax], bins=100, kde=True)
        axis = total_counts_histogram.axes[0, 0]
        axis.grid(True)
        axis.set_xlabel("Total counts")
        figure = pyplot.gcf()
        figure.set_size_inches(8, 4)

    if return_figure:
        return figure

def plot_n_genes_histogram(adata, labels=None, max_quantile=0.99, n_genes_cutoff=None, return_figure=False):
    if isinstance(adata, (list, tuple)):
        metrics_combined = _combine_qc_metrics(adata, labels)
        n_genes_pmax = numpy.quantile(metrics_combined["n_genes_by_counts"], max_quantile)
        figure, axis = matplotlib.pyplot.subplots(figsize=(8, 4))
        seaborn.histplot(
            data=metrics_combined[metrics_combined["n_genes_by_counts"] < n_genes_pmax],
            x="n_genes_by_counts",
            hue="Dataset",
            bins=100,
            kde=True,
            alpha=0.5,
            ax=axis
        )
        if n_genes_cutoff is not None:
            axis.axvline(n_genes_cutoff, linestyle="dashed", color="black")
        axis.grid(True)
        axis.set_xlabel("Number of genes")
        matplotlib.pyplot.show()
    else:
        n_genes_pmax = numpy.quantile(adata.obs["n_genes_by_counts"], max_quantile)
        n_genes_histogram = seaborn.displot(adata.obs["n_genes_by_counts"][adata.obs["n_genes_by_counts"] < n_genes_pmax], bins=100, kde=True)
        axis = n_genes_histogram.axes[0, 0]
        if n_genes_cutoff is not None:
            axis.axvline(n_genes_cutoff, linestyle="dashed", color="black")
        axis.grid(True)
        axis.set_xlabel("Number of genes")
        figure = pyplot.gcf()
        figure.set_size_inches(8, 4)

    if return_figure:
        return figure

def plot_mitochondrial_histogram(adata, labels=None, max_quantile=0.99, mitochondrial_cutoff=None, return_figure=False):
    if isinstance(adata, (list, tuple)):
        metrics_combined = _combine_qc_metrics(adata, labels)
        pct_counts_mitochondrial_pmax = numpy.quantile(metrics_combined["pct_counts_mitochondrial"], max_quantile)
        figure, axis = matplotlib.pyplot.subplots(figsize=(8, 4))
        seaborn.histplot(
            data=metrics_combined[metrics_combined["pct_counts_mitochondrial"] < pct_counts_mitochondrial_pmax],
            x="pct_counts_mitochondrial",
            hue="Dataset",
            bins=100,
            kde=True,
            alpha=0.5,
            ax=axis
        )
        if mitochondrial_cutoff is not None:
            axis.axvline(mitochondrial_cutoff, linestyle="dashed", color="black")
        axis.grid(True)
        axis.set_xlabel("Percent mitochondrial counts")
        matplotlib.pyplot.show()
    else:
        pct_counts_mitochondrial_pmax = numpy.quantile(adata.obs["pct_counts_mitochondrial"], max_quantile)
        mitochondrial_histogram = seaborn.displot(adata.obs["pct_counts_mitochondrial"][adata.obs["pct_counts_mitochondrial"] < pct_counts_mitochondrial_pmax], bins=100, kde=True)
        axis = mitochondrial_histogram.axes[0, 0]
        if mitochondrial_cutoff is not None:
            axis.axvline(mitochondrial_cutoff, linestyle="dashed", color="black")
        axis.grid(True)
        axis.set_xlabel("Percent mitochondrial counts")
        figure = pyplot.gcf()
        figure.set_size_inches(8, 4)

    if return_figure:
        return figure

def plot_total_counts_vs_n_genes_scatter(adata, labels=None, max_quantile=0.99, return_figure=False):
    if isinstance(adata, (list, tuple)):
        adatas = adata
        metrics_combined = _combine_qc_metrics(adatas, labels)
        total_counts_pmax = numpy.quantile(metrics_combined["total_counts"], max_quantile)
        pct_counts_mitochondrial_pmax = numpy.quantile(metrics_combined["pct_counts_mitochondrial"], max_quantile)

        figure, axis = matplotlib.pyplot.subplots(figsize=(8, 6))
        for single_adata, label in zip(adatas, labels):
            mask = (single_adata.obs["total_counts"] < total_counts_pmax) & (single_adata.obs["pct_counts_mitochondrial"] < pct_counts_mitochondrial_pmax)
            axis.scatter(
                single_adata.obs["total_counts"][mask],
                single_adata.obs["n_genes_by_counts"][mask],
                alpha=0.5,
                label=label,
                s=20,
                edgecolors="none"
            )

        axis.set_xlabel("Total counts")
        axis.set_ylabel("Number of genes by counts")
        axis.grid(True)
        axis.legend()
        matplotlib.pyplot.show()
    else:
        total_counts_pmax = numpy.quantile(adata.obs["total_counts"], max_quantile)
        pct_counts_mitochondrial_pmax = numpy.quantile(adata.obs["pct_counts_mitochondrial"], max_quantile)
        axis = scanpy.pl.scatter(adata[(adata.obs["total_counts"] < total_counts_pmax)*(adata.obs["pct_counts_mitochondrial"] < pct_counts_mitochondrial_pmax)], "total_counts", "n_genes_by_counts", color="pct_counts_mitochondrial", show=False, title="Percent mitochondrial counts")
        axis.set_xlabel("Total counts")
        axis.set_ylabel("Number of genes by counts")
        axis.grid(True)
        figure = axis.figure
        pyplot.show()

    if return_figure:
        return figure

def qc_plots(adata, max_quantile=0.99, mitochondrial_cutoff=None, n_genes_cutoff=None):
    adata.var["mitochondrial"] = adata.var_names.str.startswith("mt-")

    scanpy.pp.calculate_qc_metrics(
        adata, qc_vars=["mitochondrial"], inplace=True, percent_top=[], log1p=False
    )
    scanpy.pp.calculate_qc_metrics(
        adata, inplace=True, percent_top=[], log1p=False
    )

    plot_total_counts_histogram(adata, max_quantile=max_quantile)
    plot_n_genes_histogram(adata, max_quantile=max_quantile, n_genes_cutoff=n_genes_cutoff)
    plot_mitochondrial_histogram(adata, max_quantile=max_quantile, mitochondrial_cutoff=mitochondrial_cutoff)
    plot_total_counts_vs_n_genes_scatter(adata, max_quantile=max_quantile)

def plot_total_counts_violin(adata, groupby="sample", max_quantile=0.99, return_figure=False):
    total_counts_pmax = numpy.quantile(adata.obs["total_counts"], max_quantile)
    total_counts_mask = adata.obs["total_counts"] < total_counts_pmax

    figure, axis = matplotlib.pyplot.subplots(figsize=(8, 4))
    seaborn.violinplot(
        data=adata.obs[total_counts_mask],
        x=groupby,
        y="total_counts",
        ax=axis
    )
    axis.grid(True)
    axis.set_ylabel("Total counts")
    axis.set_xlabel("Sample")
    matplotlib.pyplot.show()

    if return_figure:
        return figure

def plot_n_genes_violin(adata, groupby="sample", max_quantile=0.99, n_genes_cutoff=None, return_figure=False):
    n_genes_pmax = numpy.quantile(adata.obs["n_genes_by_counts"], max_quantile)
    n_genes_mask = adata.obs["n_genes_by_counts"] < n_genes_pmax

    figure, axis = matplotlib.pyplot.subplots(figsize=(8, 4))
    seaborn.violinplot(
        data=adata.obs[n_genes_mask],
        x=groupby,
        y="n_genes_by_counts",
        ax=axis
    )
    if n_genes_cutoff is not None:
        axis.axhline(n_genes_cutoff, linestyle="dashed", color="black")
    axis.grid(True)
    axis.set_ylabel("Number of genes")
    axis.set_xlabel("Sample")
    matplotlib.pyplot.show()

    if return_figure:
        return figure

def plot_mitochondrial_violin(adata, groupby="sample", max_quantile=0.99, mitochondrial_cutoff=None, return_figure=False):
    pct_counts_mitochondrial_pmax = numpy.quantile(adata.obs["pct_counts_mitochondrial"], max_quantile)
    mitochondrial_mask = adata.obs["pct_counts_mitochondrial"] < pct_counts_mitochondrial_pmax

    figure, axis = matplotlib.pyplot.subplots(figsize=(8, 4))
    seaborn.violinplot(
        data=adata.obs[mitochondrial_mask],
        x=groupby,
        y="pct_counts_mitochondrial",
        ax=axis
    )
    if mitochondrial_cutoff is not None:
        axis.axhline(mitochondrial_cutoff, linestyle="dashed", color="black")
    axis.grid(True)
    axis.set_ylabel("Percent mitochondrial counts")
    axis.set_xlabel("Sample")
    matplotlib.pyplot.show()

    if return_figure:
        return figure

def plot_total_counts_vs_n_genes_scatter_grid(adata, groupby="sample", max_quantile=0.99, return_figure=False):
    total_counts_pmax = numpy.quantile(adata.obs["total_counts"], max_quantile)
    total_counts_mask = adata.obs["total_counts"] < total_counts_pmax
    pct_counts_mitochondrial_pmax = numpy.quantile(adata.obs["pct_counts_mitochondrial"], max_quantile)
    mitochondrial_mask = adata.obs["pct_counts_mitochondrial"] < pct_counts_mitochondrial_pmax

    filtered_adata = adata[total_counts_mask & mitochondrial_mask]
    samples = filtered_adata.obs[groupby].unique()
    n_samples = len(samples)

    # calculate grid dimensions
    n_cols = 3
    n_rows = int(numpy.ceil(n_samples / n_cols))

    # enable shared axes for synchronized limits and tick labels
    figure, axes = matplotlib.pyplot.subplots(
        n_rows,
        n_cols,
        figsize=(n_cols * 5, n_rows * 4),
        sharex=True,
        sharey=True
    )

    # ensure axes is always iterable as a flat array
    axes_flat = numpy.array(axes).flatten()

    # determine global color limits to ensure a consistent scale across all subplots
    color_min = filtered_adata.obs["pct_counts_mitochondrial"].min()
    color_max = filtered_adata.obs["pct_counts_mitochondrial"].max()

    mappable = None
    for index, sample in enumerate(samples):
        sample_adata = filtered_adata[filtered_adata.obs[groupby] == sample]

        mappable = axes_flat[index].scatter(
            sample_adata.obs["total_counts"],
            sample_adata.obs["n_genes_by_counts"],
            c=sample_adata.obs["pct_counts_mitochondrial"],
            vmin=color_min,
            vmax=color_max,
            s=3,
            edgecolors="none"
        )

        axes_flat[index].set_title(f"{sample}")
        axes_flat[index].grid(True)
        axes_flat[index].set_xlabel("Total counts")
        axes_flat[index].set_ylabel("Number of genes by counts")

    # hide any unused subplots
    for index in range(n_samples, len(axes_flat)):
        axes_flat[index].set_visible(False)

    # restrict axis labels and tick labels to the outer edges of the grid
    for axis in axes_flat:
        axis.label_outer()

    # generate a single global color bar mapped to the collection
    if mappable is not None:
        figure.colorbar(
            mappable,
            ax=axes_flat.tolist(),
            label="Percent mitochondrial counts",
            location="right"
        )

    matplotlib.pyplot.show()

    if return_figure:
        return figure

def qc_plots_sample(adata, groupby="sample", max_quantile=0.99, mitochondrial_cutoff=None, n_genes_cutoff=None):
    # flag mitochondrial genes
    adata.var["mitochondrial"] = adata.var_names.str.startswith("mt-")

    # calculate quality control metrics
    scanpy.pp.calculate_qc_metrics(
        adata, qc_vars=["mitochondrial"], inplace=True, percent_top=[], log1p=False
    )

    plot_total_counts_violin(adata, groupby=groupby, max_quantile=max_quantile)
    plot_n_genes_violin(adata, groupby=groupby, max_quantile=max_quantile, n_genes_cutoff=n_genes_cutoff)
    plot_mitochondrial_violin(adata, groupby=groupby, max_quantile=max_quantile, mitochondrial_cutoff=mitochondrial_cutoff)
    plot_total_counts_vs_n_genes_scatter_grid(adata, groupby=groupby, max_quantile=max_quantile)

def qc_plots_compare(adatas, labels, max_quantile=0.99, mitochondrial_cutoff=None, n_genes_cutoff=None):
    # flag mitochondrial genes and calculate qc metrics for all datasets
    for adata in adatas:
        adata.var["mitochondrial"] = adata.var_names.str.startswith("mt-")
        scanpy.pp.calculate_qc_metrics(
            adata, qc_vars=["mitochondrial"], inplace=True, percent_top=[], log1p=False
        )

    plot_total_counts_histogram(adatas, labels=labels, max_quantile=max_quantile)
    plot_n_genes_histogram(adatas, labels=labels, max_quantile=max_quantile, n_genes_cutoff=n_genes_cutoff)
    plot_mitochondrial_histogram(adatas, labels=labels, max_quantile=max_quantile, mitochondrial_cutoff=mitochondrial_cutoff)
    plot_total_counts_vs_n_genes_scatter(adatas, labels=labels, max_quantile=max_quantile)
