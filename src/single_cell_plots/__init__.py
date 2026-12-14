import scanpy
import seaborn
import warnings
import matplotlib
from matplotlib import pyplot
import numpy
import scipy
import pandas

# Plotting functions for single-cell data (QC plots, proportions, embeddings)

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


def compare_gene_counts(adatas, labels, gene_list, normalize=False, log_scale=False, return_figure=False):
    # filter the gene list to ensure all genes exist in all datasets
    valid_genes = [gene for gene in gene_list if all(gene in adata.var_names for adata in adatas)]

    # extract expression data and calculate the total counts for each gene
    dataframes_list = []
    for adata, label in zip(adatas, labels):
        counts = scanpy.get.obs_df(adata, valid_genes).sum()
        dataframe = pandas.DataFrame({
            "Gene": valid_genes,
            "Counts": counts.values,
            "Dataset": label
        })
        dataframes_list.append(dataframe)

    combined_dataframe = pandas.concat(dataframes_list, ignore_index=True)

    if normalize:
        combined_dataframe["Counts"] = combined_dataframe.groupby("Gene")["Counts"].transform(lambda x: x / x.max())

    # create the grouped bar plot
    figure, axis = matplotlib.pyplot.subplots(figsize=(12, 6))
    seaborn.barplot(
        data=combined_dataframe,
        x="Gene",
        y="Counts",
        hue="Dataset",
        ax=axis
    )

    # format the axes and rotate labels to prevent overlap
    axis.set_xlabel("Gene")
    axis.set_ylabel("Normalized counts" if normalize else "Total counts")
    if log_scale:
        axis.set_yscale("log")
    axis.grid(True, axis="y")
    axis.set_xticks(range(len(valid_genes)))
    axis.set_xticklabels(valid_genes, rotation=45, ha="right")
    
    matplotlib.pyplot.tight_layout()
    matplotlib.pyplot.show()

    if return_figure:
        return figure

def plot_stacked_proportions(adata, groupby, color, normalize=True, sort_groups=False, figsize=None, return_figure=False):
    # one horizontal bar per category in groupby, split by the categories in color
    # Returns the proportions table, or (proportions, figure) with return_figure
    groups = adata.obs[groupby].astype("category").cat.remove_unused_categories()
    values = adata.obs[color].astype("category").cat.remove_unused_categories()
    counts = pandas.crosstab(groups, values)
    group_sizes = counts.sum(axis=1)
    proportions = counts.div(group_sizes, axis=0) if normalize else counts

    if sort_groups:
        # sort groups by their dominant category, then by its fraction
        dominant = proportions.idxmax(axis=1).map({category: i for i, category in enumerate(proportions.columns)})
        order = pandas.DataFrame({"dominant": dominant, "fraction": -proportions.max(axis=1)}).sort_values(["dominant", "fraction"]).index
        proportions = proportions.loc[order]
        group_sizes = group_sizes.loc[order]

    # reuse the colors scanpy stored for color so the bars match the UMAPs
    categories = list(values.cat.categories)
    uns_colors = adata.uns.get(f"{color}_colors")
    if uns_colors is not None and len(uns_colors) == len(adata.obs[color].astype("category").cat.categories):
        color_map = dict(zip(adata.obs[color].astype("category").cat.categories, uns_colors))
    else:
        palette = scanpy.pl.palettes.default_20 if len(categories) <= 20 else scanpy.pl.palettes.default_102
        color_map = dict(zip(categories, palette))

    if figsize is None:
        figsize = (8, max(0.3 * len(proportions), 0.25 * len(proportions.columns)) + 1.5)
    figure, axis = matplotlib.pyplot.subplots(figsize=figsize)
    proportions.plot.barh(
        stacked=True,
        width=0.85,
        color=[color_map[category] for category in proportions.columns],
        edgecolor="white",
        linewidth=1,
        ax=axis
    )

    # label each bar with the number of cells in the group
    axis.invert_yaxis()
    x_max = 1 if normalize else group_sizes.max()
    for i, n in enumerate(group_sizes):
        axis.text(x_max * 1.01, i, f"n={n}", va="center", fontsize=8)
    axis.set_xlim(0, x_max)
    axis.set_xlabel(f"Fraction of cells in {groupby}" if normalize else "Number of cells")
    axis.set_ylabel(groupby)
    axis.legend(title=color, bbox_to_anchor=(1.12, 1), loc="upper left", frameon=False)

    matplotlib.pyplot.tight_layout()
    matplotlib.pyplot.show()

    if return_figure:
        return proportions, figure
    return proportions

def plot_embedding(adata, basis, color, ncols=2, panel_size=(5, 5), shuffle=True, seed=0, return_figure=False, **kwargs):
    # scanpy.pl.embedding with one panel per key on a constrained layout, so legends are not clipped and do not overlap
    # With shuffle, cells are plotted in random order so no category is systematically drawn on top
    # (continuous keys are still sorted by value by scanpy unless sort_order=False is passed)
    COLORBAR_BOUNDS = [1.02, 0, 0.03, 1]  # colorbar position and size relative to its panel (x, y, width, height)
    keys = [color] if isinstance(color, str) else list(color)
    if shuffle:
        # Set missing category colors on adata first, otherwise scanpy writes them to the view and copies the whole adata
        for key in keys:
            if key in adata.obs and isinstance(adata.obs[key].dtype, pandas.CategoricalDtype) and f"{key}_colors" not in adata.uns:
                n_categories = adata.obs[key].cat.categories.size
                palette = scanpy.pl.palettes.default_20 if n_categories <= 20 else scanpy.pl.palettes.default_28 if n_categories <= 28 else scanpy.pl.palettes.default_102
                adata.uns[f"{key}_colors"] = palette[:n_categories]
        adata = adata[numpy.random.default_rng(seed).permutation(adata.n_obs)]
    ncols = min(ncols, len(keys))
    nrows = int(numpy.ceil(len(keys) / ncols))
    # Each panel is a separate scanpy call, so a list of titles must be split per key (scanpy would use only the first)
    titles = kwargs.pop("title", None)
    if titles is None or isinstance(titles, str):
        titles = [titles] * len(keys)
    elif len(titles) != len(keys):
        raise ValueError(f"Got {len(titles)} titles for {len(keys)} keys")
    figure, axes = pyplot.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows), layout="constrained", squeeze=False)
    for axis, key, title in zip(axes.flat, keys, titles):
        scanpy.pl.embedding(adata, basis, color=key, ax=axis, show=False, title=title, **kwargs)
        # The constrained layout places colorbars at the outer edge of the column's right margin, which a legend in
        # another panel of the column can widen; an inset axis keeps the colorbar right next to its own panel
        for collection in axis.collections:
            if collection.colorbar is not None:
                collection.colorbar.remove()
                figure.colorbar(collection, cax=axis.inset_axes(COLORBAR_BOUNDS))
    for axis in axes.flat[len(keys):]:
        axis.set_visible(False)
    pyplot.show()

    if return_figure:
        return figure

def plot_violin(adata, key, groupby, ax=None, ylabel=None, xlabel="", rotation=45, figsize=(5, 5), **kwargs):
    # Violin plot of an obs column or gene per group, drawn with seaborn instead of scanpy.pl.violin.
    # Groups keep their category order and their colors from adata.uns[f"{groupby}_colors"], and violins are centred on
    # their ticks: seaborn dodges hue within each x position when the hue column is categorical, even when hue is the
    # same as x, so dodge is turned off. Non-finite values (e.g. unreachable cells in dpt_pseudotime) are left out.
    data = scanpy.get.obs_df(adata, keys=[key, groupby])
    data = data[numpy.isfinite(data[key].to_numpy(dtype=float))]
    if isinstance(adata.obs[groupby].dtype, pandas.CategoricalDtype):
        all_groups = list(adata.obs[groupby].cat.categories)
    else:
        all_groups = sorted(adata.obs[groupby].unique())
    order = [group for group in all_groups if group in set(data[groupby])]
    colors = adata.uns.get(f"{groupby}_colors")
    if colors is not None and len(colors) == len(all_groups):
        palette = dict(zip(all_groups, colors))
    else:
        palette = dict(zip(order, seaborn.color_palette(n_colors=len(order))))
    data[groupby] = data[groupby].astype(str)
    order = [str(group) for group in order]
    palette = {str(group): color for group, color in palette.items()}

    show = ax is None
    if ax is None:
        figure, ax = pyplot.subplots(figsize=figsize)
    violin_kwargs = dict(cut=0, inner="quartile", density_norm="width")
    violin_kwargs.update(kwargs)
    seaborn.violinplot(data=data, x=groupby, y=key, hue=groupby, order=order, hue_order=order, palette=palette,
                       dodge=False, legend=False, ax=ax, **violin_kwargs)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(key if ylabel is None else ylabel)
    if rotation:
        pyplot.setp(ax.get_xticklabels(), rotation=rotation, ha="right", rotation_mode="anchor")
    if show:
        pyplot.show()
    return ax

def plot_binned_gene_trends(adata, genes, positions, n_bins=10, x="fraction", layer=None, ncols=4, show_sem=True,
                            panel_size=(4, 3), title=None, ylabel="Mean expression", panel_titles=None, return_figure=False):
    # Mean expression of each gene in bins of equal cell count along one or more positions (obs columns, e.g. PDS and
    # pseudotime), one panel per gene and one line per position.
    # genes: gene names or numeric obs columns (e.g. gene set scores)
    # title: title of the whole figure; panel_titles: one title per gene (default: the gene names)
    # positions: an obs key, a list of obs keys, or a dict {label: obs key}
    # x="fraction": bins are drawn at their centre as a fraction of cells (0-1), so several positions share the x axis
    # x="value": bins are drawn at the mean position of their cells (only meaningful when the positions share a scale)
    # Cells with a non-finite value in any of the positions (e.g. unreachable cells in dpt_pseudotime) are left out,
    # so all lines are based on the same cells. Keys found in neither adata.var_names nor adata.obs are skipped with a
    # printed message; if none are found, a ValueError is raised.
    if isinstance(positions, str):
        positions = {positions: positions}
    elif not isinstance(positions, dict):
        positions = {key: key for key in positions}
    if x not in ("fraction", "value"):
        raise ValueError('x must be "fraction" or "value"')

    genes = list(genes)
    panel_titles = genes if panel_titles is None else list(panel_titles)
    if len(panel_titles) != len(genes):
        raise ValueError(f"Got {len(panel_titles)} panel titles for {len(genes)} genes")
    # Printed rather than warned, so the message is not hidden by warning filters. Columns added to an AnnData after a
    # view of it was made are not in the view's obs, a common reason for missing keys
    missing = [gene for gene in genes if gene not in adata.var_names and gene not in adata.obs]
    if missing:
        print(f"Not in adata.var_names or adata.obs, skipped: {', '.join(missing)}")
    panel_titles = [panel_title for gene, panel_title in zip(genes, panel_titles) if gene not in missing]
    genes = [gene for gene in genes if gene not in missing]
    if not genes:
        raise ValueError("None of the genes or obs columns were found in adata")

    position_values = adata.obs[list(positions.values())].to_numpy(dtype=float)
    keep = numpy.isfinite(position_values).all(axis=1)
    position_values = position_values[keep]
    expression = scanpy.get.obs_df(adata[keep], keys=genes, layer=layer).to_numpy(dtype=float)

    ncols = min(ncols, len(genes))
    nrows = int(numpy.ceil(len(genes) / ncols))
    figure, axes = pyplot.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                                   squeeze=False, layout="constrained")
    for (label, key), position in zip(positions.items(), position_values.T):
        bins = pandas.qcut(scipy.stats.rankdata(position), n_bins, labels=False)
        grouped = pandas.DataFrame(expression).groupby(bins)
        means = grouped.mean().to_numpy().T
        sems = grouped.sem().to_numpy().T
        if x == "fraction":
            bin_x = (numpy.arange(n_bins) + 0.5) / n_bins
        else:
            bin_x = pandas.Series(position).groupby(bins).mean().to_numpy()
        for axis, gene_means, gene_sems in zip(axes.flat, means, sems):
            line, = axis.plot(bin_x, gene_means, marker="o", markersize=3, label=label)
            if show_sem:
                axis.fill_between(bin_x, gene_means - gene_sems, gene_means + gene_sems,
                                  color=line.get_color(), alpha=0.2, linewidth=0)

    x_label = f"Fraction of cells, {n_bins} bins" if x == "fraction" else f"Bin mean, {n_bins} bins"
    for axis, panel_title in zip(axes.flat, panel_titles):
        axis.set_title(panel_title)
        if x == "fraction":
            axis.set_xlim(0, 1)
        axis.set_xlabel(x_label)
        axis.set_ylabel(ylabel)
    for axis in axes.flat[len(genes):]:
        axis.set_visible(False)
    if len(positions) > 1:
        axes[0, -1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    if title is not None:
        figure.suptitle(title)
    pyplot.show()

    if return_figure:
        return figure
