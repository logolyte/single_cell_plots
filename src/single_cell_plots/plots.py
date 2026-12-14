import matplotlib
from matplotlib import pyplot
import numpy
import pandas
import scanpy
import scipy.stats
import seaborn

# Plots of single-cell data across groups, embeddings and positions (proportions, violins, embeddings, gene trends)

def _category_colors(adata, key):
    """Color of each category of an obs column, the same as scanpy uses in embeddings, so all plots of a key match.

    adata: AnnData with key in adata.obs
    key: categorical, string or boolean obs column
    Returns a dict from category to color, covering all categories, including unused ones, so a category keeps its color
    in subsets. The colors are those stored in adata.uns[f"{key}_colors"] if there is one per category, otherwise
    scanpy's defaults: the matplotlib color cycle if it has enough colors, then default_20, default_28 and default_102,
    and grey for more than 102 categories.
    """
    values = adata.obs[key]
    if isinstance(values.dtype, pandas.CategoricalDtype):
        categories = list(values.cat.categories)
    else:
        # scanpy turns string columns into categoricals with sorted categories before plotting
        categories = sorted(values.dropna().unique())
    n_categories = len(categories)
    stored_colors = adata.uns.get(f"{key}_colors")
    if stored_colors is not None and len(stored_colors) == n_categories:
        return dict(zip(categories, stored_colors))
    cycle_colors = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    if len(cycle_colors) >= n_categories:
        palette = cycle_colors
    elif n_categories <= 20:
        palette = scanpy.pl.palettes.default_20
    elif n_categories <= 28:
        palette = scanpy.pl.palettes.default_28
    elif n_categories <= len(scanpy.pl.palettes.default_102):
        palette = scanpy.pl.palettes.default_102
    else:
        palette = ["grey"] * n_categories
    return dict(zip(categories, palette[:n_categories]))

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

    # same colors as in the embeddings, so the bars match the UMAPs
    color_map = _category_colors(adata, color)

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
                adata.uns[f"{key}_colors"] = list(_category_colors(adata, key).values())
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
    # Groups keep their category order and the colors they have in the embeddings, and violins are centred on
    # their ticks: seaborn dodges hue within each x position when the hue column is categorical, even when hue is the
    # same as x, so dodge is turned off. Non-finite values (e.g. unreachable cells in dpt_pseudotime) are left out.
    data = scanpy.get.obs_df(adata, keys=[key, groupby])
    data = data[numpy.isfinite(data[key].to_numpy(dtype=float))]
    palette = _category_colors(adata, groupby)
    order = [group for group in palette if group in set(data[groupby])]
    data[groupby] = data[groupby].astype(str)
    order = [str(group) for group in order]
    palette = {str(group): color for group, color in palette.items()}

    show = ax is None
    if ax is None:
        figure, ax = pyplot.subplots(figsize=figsize)
    # seaborn desaturates fill colors to 75% by default, which would make the groups paler than in the embeddings
    violin_kwargs = dict(cut=0, inner="quartile", density_norm="width", saturation=1)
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
