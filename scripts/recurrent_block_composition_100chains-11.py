''' re-examining block composition for many model chains. 
Main changes to 3 chains analysis includes handling flexible thresholds to try examine general patterns of recurrency across blocks.

- Note: this newer data also includes clusters for non-hypergraph methods for comp.

'''


import re, ast
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle, Patch
import seaborn as sns
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

# set parent path 
parent_path = Path(__file__).resolve().parent.parent
os.chdir(parent_path)

#%% import data

# hypergraph model data 
d = pd.read_csv('data_mohammad/202611_fullmodel/final_results.csv', index_col=0)
# non hypergraph models
og_models = [col for col in d.columns if col.endswith('_K17')]
models = [re.sub(r'_+fixedK|__K17', '', mod) for mod in og_models] # all have fixed k and k17
d.rename(columns=dict(zip(og_models, models)), inplace=True)
unweighted_mask = [mod for mod in models if 'unweighted' in mod]
undirected_mask = [mod for mod in models if 'undirected' in mod]
hypergraph_mask = [mod for mod in models if ('hypergraph' in mod) or ('our_method' in mod)]

# for grapsh to keep it easier, let's do a specific subset with spacing and meta colours
model_order = [ 'leiden_undirected__unweighted',
               'leiden_undirected__weighted',
                'louvain_undirected__unweighted',
                'louvain_undirected__weighted',
                'undirected_adjacency_unweighted',
                'undirected_adjacency_weighted',
                'directed_adjacency_unweighted',
                'directed_adjacency',
                'directed_adjacency_size_weighted',
                'leiden_directed__unweighted',
                'leiden_directed__weighted',
                'undirected_hypergraph','directed_hypergraph_laplacian', 'directed_hypergraph_svd',
                'our_method__best_LL' # here
                ]

def _base_name(mod):
    ''' strip weighting / variant suffix so paired models share a base name '''
    return re.sub(r'_+(un)?weighted$', '', mod)

small_gap, large_gap = 0.5, 1.5
section_ends = ['leiden_directed__weighted', 'directed_hypergraph_svd']
x_pos = []
x = 0.0
for i, mod in enumerate(model_order):
    if i > 0:
        if model_order[i-1] in section_ends:
            x += 1 + large_gap
        elif _base_name(mod) != _base_name(model_order[i-1]):
            x += 1 + small_gap
        else:
            x += 1
    x_pos.append(x)
x_pos = dict(zip(model_order, x_pos))

# hue = graph type (blue undirected, purple directed, green hypergraph); light = unweighted, dark = weighted
color_scheme = {'undirect_unweighted': '#9ecae1', 'undirect_weighted': '#3182bd',
                'direct_unweighted': '#bcbddc', 'direct_weighted': '#756bb1',
                'undirected_hypergraph': '#a1d99b', 'directed_hypergraph': '#31a354'}
color_labels = {'undirect_unweighted': 'undirected, unweighted', 'undirect_weighted': 'undirected, weighted',
                'direct_unweighted': 'directed, unweighted', 'direct_weighted': 'directed, weighted',
                'undirected_hypergraph': 'undirected hypergraph', 'directed_hypergraph': 'directed hypergraph'}
color_legend = [Patch(facecolor=color_scheme[k], label=color_labels[k]) for k in color_scheme]
# display names with direction / weighting stripped (those are carried by colour)
nice_name = {
    'leiden_undirected__unweighted': 'Leiden',
    'leiden_undirected__weighted': 'Leiden',
    'louvain_undirected__unweighted': 'Louvain',
    'louvain_undirected__weighted': 'Louvain',
    'undirected_adjacency_unweighted': 'Adjacency',
    'undirected_adjacency_weighted': 'Adjacency',
    'directed_adjacency_unweighted': 'Adjacency',
    'directed_adjacency': 'Adjacency',
    'directed_adjacency_size_weighted': 'Adjacency (size weighted)',
    'leiden_directed__unweighted': 'Leiden',
    'leiden_directed__weighted': 'Leiden',
    'undirected_hypergraph': 'Hypergraph',
    'directed_hypergraph_laplacian': 'Hypergraph Laplacian',
    'directed_hypergraph_svd': 'Hypergraph SVD',
    'our_method__best_LL': 'Our method',
}

def group_ticks(models, x_pos, nice_name):
    ''' one tick per run of consecutive models sharing a display name and base name, centred on the run '''
    ticks, labels = [], []
    i = 0
    while i < len(models):
        j = i
        while (j + 1 < len(models) and nice_name[models[j+1]] == nice_name[models[i]]
               and _base_name(models[j+1]) == _base_name(models[i])):
            j += 1
        ticks.append(np.mean([x_pos[m] for m in models[i:j+1]]))
        labels.append(nice_name[models[i]])
        i = j + 1
    return ticks, labels
model_to_color = {
    'leiden_undirected__unweighted': color_scheme['undirect_unweighted'],
    'leiden_undirected__weighted': color_scheme['undirect_weighted'],
    'louvain_undirected__unweighted': color_scheme['undirect_unweighted'],
    'louvain_undirected__weighted': color_scheme['undirect_weighted'],
    'undirected_adjacency_unweighted': color_scheme['undirect_unweighted'],
    'undirected_adjacency_weighted': color_scheme['undirect_weighted'],
    'directed_adjacency_unweighted': color_scheme['direct_unweighted'],
    'directed_adjacency': color_scheme['direct_weighted'],
    'directed_adjacency_size_weighted': color_scheme['direct_weighted'],
    'leiden_directed__unweighted': color_scheme['direct_unweighted'],
    'leiden_directed__weighted': color_scheme['direct_weighted'],
    'undirected_hypergraph': color_scheme['undirected_hypergraph'],
    'directed_hypergraph_laplacian': color_scheme['directed_hypergraph'],
    'directed_hypergraph_svd': color_scheme['directed_hypergraph'],
    'our_method__best_LL': color_scheme['directed_hypergraph']
}


# connectome data 
sens = pd.read_csv('init_data/sensory_neurons.csv')
sens['skids'] = sens['skids'].apply(ast.literal_eval)
skid_to_sens = {}
for mod, skids in zip(sens['modality'], sens['skids']):
    for skid in skids:
        skid_to_sens[skid] = mod
con = pd.read_csv('init_data/connector_details2025.csv', usecols=['presynaptic_to', 'postsynaptic_to'])
con['postsynaptic_to'] = con['postsynaptic_to'].apply(ast.literal_eval)

#
names = pd.read_csv('init_data/skid_to_name_wMB.csv')
names['skid'] = names['skid'].astype(int)
skid_to_name = dict(zip(names['skid'], names['name']))

skidhemi = pd.read_csv('init_data/skid_hemisphere.csv')
skidhemi['skid'] = skidhemi['skid'].astype(int)
skid_to_hemi = dict(zip(skidhemi['skid'], skidhemi['hemisphere']))
d['hemi'] = d['skeleton_id'].map(skid_to_hemi)

# add more metadata to d 
d['ct_sens'] = d.apply(lambda row: skid_to_sens.get(row.skeleton_id, None) if row.skeleton_id in skid_to_sens else row.celltype, axis=1)

ct_order = [ 'sensories', 'ascendings', 'PNs','PNs-somato','LNs','LHNs',  'KCs','MBINs','MBONs','MB-FBNs', 'CNs',   'FFNs','pre-dVNCs', 'pre-dSEZs', 'dSEZs',  'dVNCs','RGNs']
ct_sens_order = list(np.unique(list(skid_to_sens.values()))) + ct_order[1:]

d['real_name'] = d['skeleton_id'].map(skid_to_name)
#%% examine general features of blocks: dimensionality etc 
mpl.rcParams.update({
    'font.size': 16,
    'axes.spines.top': False,
    'axes.spines.right': False
})

# get effective size of each block in each chain
block_size_threshold = 3
n_blocks_above_thresh = {c: (d[c].value_counts() >= block_size_threshold).sum() for c in model_order}

fig, ax = plt.subplots(figsize=(5, 5))
ax.bar([x_pos[c] for c in model_order], [n_blocks_above_thresh[c] for c in model_order],
       width=1.0, color=[model_to_color.get(c, 'grey') for c in model_order])
ticks, labels = group_ticks(model_order, x_pos, nice_name)
ax.set_xticks(ticks)
ax.set_xticklabels(labels, rotation=90)
ax.set_yticks(np.arange(0, 17.1, 5))
ax.set_ylabel('Effective dimensionality \n(>2 members)')
ax.legend(handles=color_legend, bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)

#%% LR matching: how many left/right pairs land in the same block per model

pairs = pd.read_csv('init_data/pairs-2022-02-14.csv')
pairs['leftid'] = pairs['leftid'].astype(int)
pairs['rightid'] = pairs['rightid'].astype(int)
pairs['pairid'] = np.arange(len(pairs))
skid_to_pair = dict(zip(pairs['leftid'], pairs['pairid']))
skid_to_pair.update(dict(zip(pairs['rightid'], pairs['pairid'])))
d['pairid'] = d['skeleton_id'].map(skid_to_pair)

# only pairs where both partners are present in the data and assigned a block (same 343 neurons are unassigned in every model)
complete_pairs = d.dropna(subset=['pairid'] + model_order).groupby('pairid').filter(lambda g: len(g) == 2)
n_pairs = complete_pairs['pairid'].nunique()
# a pair is matched in a model if both partners carry the same block label
n_matched = {c: (complete_pairs.groupby('pairid')[c].nunique() == 1).sum() for c in model_order}
n_unmatched = {c: n_pairs - n_matched[c] for c in model_order}

fig, ax = plt.subplots(figsize=(5, 5))
xs = [x_pos[c] for c in model_order]
cols = [model_to_color.get(c, 'grey') for c in model_order]
matched_heights = [n_matched[c] for c in model_order]
ax.bar(xs, matched_heights, width=1.0, color=cols)
ax.bar(xs, [n_unmatched[c] for c in model_order], bottom=matched_heights, width=1.0, color=cols, alpha=0.3)
ticks, labels = group_ticks(model_order, x_pos, nice_name)
ax.set_xticks(ticks)
ax.set_xticklabels(labels, rotation=90)
ax.set_ylabel('LR pairs in same block')
match_legend = [Patch(facecolor='grey', label='matched'), Patch(facecolor='grey', alpha=0.3, label='unmatched')]
ax.legend(handles=color_legend + match_legend, bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)

#%% block spread: how evenly are cells distributed across blocks in each model

def block_spread(labels, n_blocks=None):
    ''' normalised Shannon entropy of block sizes: 0 = all cells in one block, 1 = all blocks equal size.
    n_blocks sets the normalisation (defaults to the number of occupied blocks). '''
    p = labels.value_counts(normalize=True).values
    n_blocks = n_blocks or len(p)
    return -(p * np.log(p)).sum() / np.log(n_blocks)

spread = {c: block_spread(d[c], n_blocks=17) for c in model_order}

fig, ax = plt.subplots(figsize=(5, 5))
ax.bar([x_pos[c] for c in model_order], [spread[c] for c in model_order],
       width=1.0, color=[model_to_color.get(c, 'grey') for c in model_order])
ticks, labels = group_ticks(model_order, x_pos, nice_name)
ax.set_xticks(ticks)
ax.set_xticklabels(labels, rotation=90)
ax.set_ylim(0, 1)
ax.set_ylabel('Block spread\n(normalised entropy)')
ax.legend(handles=color_legend, bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False)

#%% create a confusion matrix for block assignments with cell types

def confusion_matrix_blocks_vs_celltypes(block_col, celltype_col, df, celltype_order=None):
    ''' blocks x celltypes count matrix; columns follow celltype_order if given (types absent from df are dropped) '''
    matrix = pd.crosstab(df[block_col], df[celltype_col])
    if celltype_order is not None:
        matrix = matrix.reindex(columns=[ct for ct in celltype_order if ct in matrix.columns])
    return matrix

def plot_confusion_matrix(matrix, title='', row_norm=False, figsize=(10, 8)):
    fig, ax = plt.subplots(figsize=figsize)
    m = matrix.T
    if row_norm:
        m = m.div(m.sum(axis=1), axis=0)
    fmt = '.2f' if row_norm else '.0f'
    labels = m.map(lambda v: '' if v == 0 else f'{v:{fmt}}')  # hide zero annotations; fmt is ignored when annot is strings
    sns.heatmap(m, ax=ax, cmap='Oranges', annot=labels, fmt='', annot_kws={'size': 9}, xticklabels=True, yticklabels=True)
    
    ax.set_title(title)

# sort mdoels by nice_name keys

for model in model_order[:]:
    matrix = confusion_matrix_blocks_vs_celltypes(model, 'ct_sens', d, celltype_order=ct_sens_order)
    # plot_confusion_matrix(matrix, title=f'{model}')
    plot_confusion_matrix(matrix, title=f'{model} (row-normalised)', row_norm=True)

#%% confusion matrix multipanel: raw celltype x block counts for every model, one row of panels per model type,
# unused panels in a row are hidden. Blocks are ordered by their dominant celltype so structure lines up across models.
model_rows = [
    ('undirected unweighted', ['leiden_undirected__unweighted', 'louvain_undirected__unweighted', 'undirected_adjacency_unweighted']),
    ('undirected weighted', ['leiden_undirected__weighted', 'louvain_undirected__weighted', 'undirected_adjacency_weighted']),
    ('directed unweighted', ['directed_adjacency_unweighted', 'leiden_directed__unweighted']),
    ('directed weighted', ['directed_adjacency', 'directed_adjacency_size_weighted', 'leiden_directed__weighted']),
    ('undirected hypergraph', ['undirected_hypergraph']),
    ('directed hypergraph', ['directed_hypergraph_laplacian', 'directed_hypergraph_svd']),
    ('our method', ['our_method__best_LL']),
]
ncol = max(len(ms) for _, ms in model_rows)
fig, axs = plt.subplots(len(model_rows), ncol, figsize=(3.2 * ncol, 2.9 * len(model_rows)), squeeze=False)
for r, (row_name, models) in enumerate(model_rows):
    for c, ax in enumerate(axs[r]):
        if c >= len(models):
            ax.axis('off')
            continue
        m = confusion_matrix_blocks_vs_celltypes(models[c], 'ct_sens', d, celltype_order=ct_sens_order).T  # celltypes x blocks
        m = m[m.idxmax(axis=0).map(list(m.index).index).sort_values(kind='stable').index]  # columns by dominant celltype
        m.columns = [f'{int(b)}' for b in m.columns]
        labels = m.map(lambda v: '' if v == 0 else f'{v:.0f}')
        sns.heatmap(m, ax=ax, cmap='Oranges', annot=labels, fmt='', annot_kws={'size': 3.5}, cbar=False,
                    xticklabels=True, yticklabels=(c == 0))
        ax.set_title(nice_name[models[c]], fontsize=8, loc='left')
        ax.tick_params(labelsize=5, length=0)
        ax.set_xlabel('block', fontsize=6)
        ax.set_ylabel(row_name if c == 0 else '', fontsize=8, fontweight='bold')
fig.suptitle('Celltype x block counts per model (colour scale per panel; blocks ordered by dominant celltype)', x=0.01, ha='left', fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.99))  # leave room for the suptitle

#%% LR split by celltype: complete LR pairs in the same block vs split across blocks, per celltype;
# below it, the share of assigned neurons with no complete pair (only drawn for celltypes where some exist)

def lr_split_by_celltype(model, df=d, pairs_df=complete_pairs, ct_col='ct_sens', ct_order=ct_sens_order):
    ''' per celltype: complete LR pairs whose partners share a block ('matched') or not ('split') in this model,
    and the fraction of this model's assigned neurons that are not part of a complete pair.
    A pair takes the celltype of its first-listed partner, so mixed-type pairs are counted once. '''
    by_pair = pairs_df.groupby('pairid')
    pair_ct = by_pair[ct_col].first()
    matched = by_pair[model].nunique() == 1
    out = pd.DataFrame({'matched': matched.groupby(pair_ct).sum(),
                        'split': (~matched).groupby(pair_ct).sum()})
    n_assigned = df.dropna(subset=[model])[ct_col].value_counts()
    n_paired = pairs_df[ct_col].value_counts().reindex(n_assigned.index, fill_value=0)
    out = out.reindex([ct for ct in ct_order if ct in n_assigned.index]).fillna(0)
    out['frac_unpaired'] = 1 - n_paired / n_assigned
    return out

def plot_lr_split_by_celltype(model, ct_col='ct_sens', ct_order=ct_sens_order):
    t = lr_split_by_celltype(model, ct_col=ct_col, ct_order=ct_order)
    col = model_to_color.get(model, 'grey')
    x = np.arange(len(t))
    fig, (ax, ax_u) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.1})
    ax.bar(x, t['matched'], color=col, label='same block')
    ax.bar(x, t['split'], bottom=t['matched'], color=col, alpha=0.3, label='split across blocks')
    ax.set_ylabel('LR pairs')
    ax.set_title(f'{nice_name[model]}: LR pairs per celltype', loc='left')
    ax.legend(frameon=False)
    has_unpaired = t['frac_unpaired'] > 0
    ax_u.bar(x[has_unpaired], 100 * t.loc[has_unpaired, 'frac_unpaired'], color='grey')
    ax_u.set_ylabel('% neurons\nnot in pairs')
    ax_u.set_ylim(0, 100)
    ax_u.set_xticks(x)
    ax_u.set_xticklabels(t.index, rotation=90, fontsize=10)
    return t

for model in model_order[:]:
    lr_split_ct = plot_lr_split_by_celltype(model)

#%% celltype spread across blocks, per model (size-independent)

def celltype_spread(labels, n_blocks=17):
    ''' probability that two distinct cells of this group sit in different blocks
    (Gini-Simpson, sampled without replacement so unbiased for small groups),
    divided by the maximum achievable for a group of this size spread over n_blocks.
    0 = all in one block, 1 = as evenly spread as the group size allows. NaN for groups of < 2 cells. '''
    counts = labels.value_counts().values
    n = counts.sum()
    if n < 2:
        return np.nan
    same = (counts * (counts - 1)).sum() / (n * (n - 1))
    q, r = divmod(n, n_blocks)   # most even split: r blocks of q+1 cells, the rest q
    same_min = (r * (q + 1) * q + (n_blocks - r) * q * (q - 1)) / (n * (n - 1))
    return (1 - same) / (1 - same_min)

ct_spread = pd.DataFrame(index=ct_sens_order, columns=model_order, dtype=float)
for ct, grp in d.groupby('ct_sens'):
    for c in model_order:
        ct_spread.loc[ct, c] = celltype_spread(grp[c])
ct_spread = ct_spread.dropna(how='all')

fig, (ax_strip, ax) = plt.subplots(2, 1, figsize=(8,7),
                                   gridspec_kw={'height_ratios': [0.3, 10], 'hspace': 0.02})
spread_labels = ct_spread.map(lambda v: '' if (pd.isna(v) or v == 0) else f'{v:.2f}')  # hide zeros / NaNs
sns.heatmap(ct_spread, ax=ax, cmap='Oranges', vmin=0, vmax=1, annot=spread_labels, fmt='',
            annot_kws={'size': 7}, xticklabels=[nice_name[c] for c in model_order], yticklabels=True,
            cbar_kws={'label': 'Celltype spread across blocks'})
ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=9)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=9)
ax.set_xlabel('')
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=9)
cbar.set_label('Celltype spread across blocks', size=10)
# colour strip over the columns carrying direction / weighting
ax_strip.bar(np.arange(len(model_order)) + 0.5, 1, width=1.0,
             color=[model_to_color.get(c, 'grey') for c in model_order])
ax_strip.set_xlim(0, len(model_order))
ax_strip.axis('off')
ax_strip.legend(handles=color_legend, bbox_to_anchor=(0, 1.1), loc='lower left', ncol=3, frameon=False, fontsize=9)
# the colourbar shrinks the heatmap axes, so match the strip to its final width
hm_pos, strip_pos = ax.get_position(), ax_strip.get_position()
ax_strip.set_position([hm_pos.x0, strip_pos.y0, hm_pos.width, strip_pos.height])

#%% ===== single-model block characterisation (adapted from recurrent_block_composition.py) =====
# the source script compared recurring families across 3 chains; here there is one clustering,
# so each block is treated as a 'family' and the cross-chain table becomes a per-block summary.
MODEL = 'our_method__best_LL'
mpl.rcParams.update({'font.size': 10, 'legend.fontsize': 10})
d['block'] = d[MODEL]  # float; NaN = neuron not assigned by this model
print(f'{MODEL}: {d.block.isna().sum()} of {len(d)} neurons unassigned, excluded below')

#%% sensory order: 1 + hops from nearest sensory neuron, per modality via virtual source nodes
SYN = 3  # min synapses for an edge
e = con.explode('postsynaptic_to').dropna().astype(int).value_counts().reset_index()
e = e[(e['count'] >= SYN) & (e.presynaptic_to != e.postsynaptic_to)]
sx = sens.explode('skids').astype({'skids': int})
nodes = np.unique(np.r_[e.presynaptic_to, e.postsynaptic_to, sx.skids, d.skeleton_id])
n, mods = len(nodes), list(sens.modality)
rows = np.r_[np.searchsorted(nodes, e.presynaptic_to), n + sx.modality.map({m: k for k, m in enumerate(mods)})]
cols = np.r_[np.searchsorted(nodes, e.postsynaptic_to), np.searchsorted(nodes, sx.skids)]
A = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n + len(mods),) * 2)
dist = shortest_path(A, directed=True, unweighted=True, indices=np.arange(n, n + len(mods)))[:, :n]
dd = pd.DataFrame(dist.T, index=nodes, columns=mods).loc[d.skeleton_id].set_index(d.index)
d['order'] = dd.min(1).where(d.celltype != 'sensories', 1)
lead = dd.eq(dd.min(1), axis=0) & np.isfinite(dd)  # modalities reaching neuron at its order

# block order for all plots below: sensory -> motor (mean sensory order), ties by size
blk = d.groupby('block').agg(n=('skeleton_id', 'size'), mean_order=('order', lambda s: s[np.isfinite(s)].mean()))  # ignores neurons unreachable from sensories
blk['top_ct'] = d.groupby('block').celltype.agg(lambda s: f'{s.value_counts(normalize=True).index[0]} {s.value_counts(normalize=True).iloc[0]:.0%}')
# LR consistency: of complete LR pairs touching the block, fraction with both partners inside it
pair_blocks = d.loc[complete_pairs.index].groupby('pairid')['block'].agg(set)
blk['lr_consistent'] = [np.mean([s == {b} for s in pair_blocks if b in s]) for b in blk.index]
blk = blk.sort_values(['mean_order', 'n'], ascending=[True, False])
# block id -> display name; edit the values once blocks are interpreted
block_names = {
    '0': 'MB core', '1': 'MB feedback', '2': 'LH feedforward', '3': 'Olfactory feedback', '4': 'Proprio premotor, MB-modulated', '5': 'Olfactory feedforward',
    '6': 'Enteric to RGN', '7': 'Somatosensory premotor relay', '8': 'Enteric and respiratory sensory and SEZ', '9': 'Gustatory PNs to LH', '10': 'Convergence and pre-descending', '11': 'Somatosensory input hub',
    '12': 'Gustatory sensory to PN', '13': 'proprioceptive feedforward and premotor', '14': 'LH to MB relay', '15': 'Somatosensory premotor (recurrent)', '16': 'Gustatory sensories',
}
blocks = [block_names[str(int(b))] for b in blk.index]
d['family'] = d['block'].map(lambda b: block_names[str(int(b))] if pd.notna(b) else np.nan)
blk.index = blocks

#%% plot A (adapted): per-block summary table
stat_col = {'LR consistent ≥ 80%': '#dbeafe', '60–80%': '#dcf2e3', '< 60%': '#fde4d6'}
lr_col = lambda v: list(stat_col.values())[0 if v >= 0.8 else 1 if v >= 0.6 else 2]
fig, ax = plt.subplots(figsize=(12, 0.4 * len(blk) + 1.4))
kw, hkw = dict(va='center', color='#333'), dict(va='center', color='#999')
xs = [0, 3.7, 4.5, 7.0, 8.8]  # name column gets ~3.5 units for long block names
for i, (f, r) in enumerate(blk.iterrows()):
    ax.text(xs[0], i, f, **kw)
    ax.text(xs[1], i, f'{r.n:.0f}', ha='center', **kw)
    ax.text(xs[2], i, r.top_ct, ha='left', **kw)
    ax.add_patch(Rectangle((xs[3] - .6, i - .3), 1.2, .6, color=lr_col(r.lr_consistent), lw=0))
    ax.text(xs[3], i, f'{r.lr_consistent:.2f}', ha='center', **kw)
    ax.text(xs[4], i, f'{r.mean_order:.2f}', ha='center', **kw)
    ax.axhline(i + .5, color='#eee', lw=0.5)
for x, h, ha in zip(xs, ['Block', 'n', 'Top cell type', 'LR consistency', 'Mean sensory\norder'], ['left', 'center', 'left', 'center', 'center']):
    ax.text(x, -1.1, h, ha=ha, **hkw)
ax.axhline(-.5, color='#ddd', lw=0.5)
ax.set(xlim=(0, 9.6), ylim=(len(blk) - .3, -1.9)); ax.axis('off')
ax.legend(handles=[Patch(color=v, label=k) for k, v in stat_col.items()], loc='upper left', bbox_to_anchor=(0, 0), ncol=3, frameon=False)
ax.set_title(f'{nice_name[MODEL]}: block summary', loc='center')
fig.tight_layout()

#%% plot B: block composition, sensory order, leading modalities
rank_col, grey = ['#4a9eed', '#f28e3c', '#6cc774', '#ec7fb4'], '#d6d6d6'
fig, axs = plt.subplots(len(blocks), 3, figsize=(13, 0.5 * len(blocks) + 0.6), gridspec_kw={'width_ratios': [3, 1.3, 1.1]})

def hbar(ax, vals, colors, inside=False, fs=None):
    x = 0
    for v, c in zip(vals, colors):
        ax.barh(0.75, v, left=x, height=0.4, color=c)   # bar occupies 0.55-0.95; labels sit below 0.3
        if inside and v >= 0.1: ax.text(x + v / 2, 0.75, f'{v:.0%}', ha='center', va='center', fontsize=fs)
        x += v
    ax.set(xlim=(0, 1), ylim=(-0.35, 1.05)); ax.axis('off')

for i, f in enumerate(blocks):
    g = d[d.family == f]
    ct = g.celltype.value_counts(normalize=True)
    parts = [*ct.iloc[:4].items(), ('other', ct.iloc[4:].sum())]
    hbar(axs[i, 0], [p for _, p in parts], rank_col + [grey])
    t = axs[i, 0].text(0, -0.3, '', fontsize=8, va='center')
    for (k, p), c in zip(parts, rank_col + ['grey']):
        t = axs[i, 0].annotate(f'{k} {p:.0%}  ', xy=(1, 0), xycoords=t, va='bottom', color=c)
    axs[i, 0].text(-0.02, 0.5, f'{f}\n(n={len(g)})', ha='right', va='center')
    o = g.order.value_counts(normalize=True).reindex([1, 2, 3, 4], fill_value=0)
    hbar(axs[i, 1], [*o, 1 - o.sum()], rank_col + [grey], inside=True)
    m = lead.loc[g.index].mean().nlargest(2)
    axs[i, 2].text(0, 0.5, ''.join(f'{k} {v:.0%} \n' for k, v in m.items()), va='center'); axs[i, 2].axis('off')
for a, h in zip(axs[0], ['Cell-type composition', 'Sensory order', 'Leading modalities']): a.set_title(h, loc='left', color='grey')
fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(rank_col, ['1st', '2nd', '3rd', '4th'])], loc='lower left', ncol=4, frameon=False, title='Sensory order', alignment='left')
fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.05, hspace=0.35, wspace=0.08)

#%% plot B2: per-modality sensory order per block
# each cell: order of the block's neurons counted from that modality alone (dd[m]); text = top cell types at the dominant order
fig, axs = plt.subplots(len(blocks), len(mods), figsize=(1.7 * len(mods) + 1.5, 0.55 * len(blocks) + 0.9), squeeze=False)
for i, f in enumerate(blocks):
    g = d[d.family == f]
    for j, m in enumerate(mods):
        ax = axs[i, j]
        om = dd.loc[g.index, m]
        o = om.value_counts(normalize=True).reindex([1, 2, 3, 4], fill_value=0)
        hbar(ax, [*o, 1 - o.sum()], rank_col + [grey], inside=True, fs=7)
        if o.max() >= 0.1:  # skip when the block is essentially unreached from this modality
            k = o.idxmax()  # dominant order for this modality
            ct = g.celltype[om == k].value_counts(normalize=True).head(2)
            ax.text(0, -0.3, ', '.join(f'{c} {p:.0%}' for c, p in ct.items()), fontsize=7, va='center', color=rank_col[int(k) - 1])
        if i == 0: ax.set_title(m, loc='left', color='grey', fontsize=9)
    axs[i, 0].text(-0.04, 0.5, f'{f}\n(n={len(g)})', ha='right', va='center', transform=axs[i, 0].transAxes)
fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(rank_col + [grey], ['1st', '2nd', '3rd', '4th', '>4th / unreached'])],
           loc='lower left', ncol=5, frameon=False, title='Sensory order from that modality (text: main cell types at the dominant order)', alignment='left')
fig.subplots_adjust(left=0.06, right=0.995, top=0.95, bottom=0.06, hspace=0.4, wspace=0.12)

#%% connectivity partners per block: every postsynaptic_to entry is a target occurrence (repeats kept)
ct_all = pd.read_csv('init_data/neuron_details_with_nt.csv').set_index('skeleton_id').celltype
nm = lambda c: {'sensories': 'sensory', 'PNs-somato': 'PN-somato', 'MB-FBNs': 'FBN'}.get(c, c.rstrip('s'))
skid_fam = d.set_index('skeleton_id').family
ex = con.reset_index(names='cid').explode('postsynaptic_to').dropna().astype(int)
ex['pos'] = ex.groupby('cid').cumcount()
ex['pre_ct'], ex['post_ct'] = ex.presynaptic_to.map(ct_all).map(nm, na_action='ignore'), ex.postsynaptic_to.map(ct_all).map(nm, na_action='ignore')
ex['pre_fam'], ex['post_fam'] = ex.presynaptic_to.map(skid_fam), ex.postsynaptic_to.map(skid_fam)
pp = ex.merge(ex[['cid', 'pos', 'post_ct']], on='cid', suffixes=('', '_peer')).query('pos != pos_peer').dropna(subset=['post_ct', 'post_ct_peer'])

THRESH = 0.1  # show every category making up > THRESH of that block's column
def top(s): v = s.dropna().value_counts(normalize=True); return [f'{k} {p:.0%}' for k, p in v[v > THRESH].items()]
part = pd.DataFrame({f: {
    'Consists of': top(d[d.family == f].celltype.map(nm)),
    'Targeted by': top(ex[ex.post_fam == f].pre_ct),
    'Targets': top(ex[ex.pre_fam == f].post_ct),
    'Outgoing co-target pairs': top(pp[(pp.pre_fam == f) & (pp.pos < pp.pos_peer)][['post_ct', 'post_ct_peer']].apply(lambda r: ' + '.join(sorted(r)), axis=1)),
    'Incoming source → peer': top(pp[pp.post_fam == f].dropna(subset='pre_ct').pipe(lambda x: x.pre_ct + ' → ' + x.post_ct_peer)),
} for f in blocks}).T

#%% plot C: partner table (split into chunks so 17 blocks stay readable)
chip_col = dict(zip(part.columns, ['#eeeeee', '#dbeafe', '#fde4d6', '#dcf2e3', '#fbe0ea']))
L = 0.45  # line spacing for stacked chips

def plot_partner_table(part, title=''):
    nrow = part.map(len).max(1).clip(lower=1)
    y0 = np.r_[0, np.cumsum(L * nrow + 0.4)]  # row tops, height grows with stacked chips
    fig, ax = plt.subplots(figsize=(14, 0.6 * y0[-1] + 1))
    xs = [0, 0.12, 0.27, 0.42, 0.57, 0.78]
    for i, (f, r) in enumerate(part.iterrows()):
        ax.text(0, y0[i], f, va='bottom')
        for x, c in zip(xs[1:], part.columns):
            for j, item in enumerate(r[c]):
                ax.text(x, y0[i] + L * j, item, va='bottom', bbox=dict(boxstyle='round,pad=0.3', fc=chip_col[c], ec='none'))
        ax.axhline(y0[i + 1] - 0.6, color='#eee', lw=0.8)
    for x, h in zip(xs, ['Block', *part.columns]): ax.text(x, -0.7, h, color='grey', va='bottom')
    ax.set(xlim=(0, 1), ylim=(y0[-1], -0.9)); ax.axis('off')
    ax.text(0, y0[-1] + 0.2, f'Threshold for inclusion: {THRESH:.0%}', color='grey', va='bottom')
    if title: ax.set_title(title, loc='left')
    fig.tight_layout()
    return fig

CHUNK = 9
for k in range(0, len(part), CHUNK):
    plot_partner_table(part.iloc[k:k + CHUNK], title=f'{nice_name[MODEL]}: connectivity partners per block ({k + 1}–{min(k + CHUNK, len(part))})')

#%% co-targeting matrices: one panel per presynaptic group; each panel is a group x group matrix of how often
# two postsynaptic groups are hit by the same connector (fraction of that panel's co-target pairs, symmetric,
# diagonal = both targets in the same group). Figure 1 groups by celltype, figure 2 by block.
co = ex.merge(ex[['cid', 'pos', 'post_ct', 'post_fam']], on='cid', suffixes=('', '_peer')).query('pos < pos_peer')  # each unordered target pair once

def cotarget_matrix(co, post_col, order):
    ''' symmetric order x order matrix: fraction of co-target pairs made of groups (A, B) '''
    m = pd.crosstab(co[post_col], co[f'{post_col}_peer']).reindex(index=order, columns=order, fill_value=0)
    s = m + m.T
    np.fill_diagonal(s.values, np.diag(m))  # same-group pairs are counted once in m, so undo the doubling
    return s / m.values.sum() if m.values.sum() else s.astype(float)

def plot_cotarget_panels(co, pre_col, post_col, pre_order, post_order, title, tick_labels=None, ncol=5):
    ''' one heatmap per presynaptic group in pre_order (groups with no co-target pairs are skipped);
    colour scale is per panel, the panel max is written in its title. tick_labels replaces post_order on the axes. '''
    tick_labels = tick_labels or post_order
    pre_groups = [g for g in pre_order if g in set(co[pre_col].dropna())]
    nrow = int(np.ceil(len(pre_groups) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(2.7 * ncol + 0.5, 2.6 * nrow + 0.8), squeeze=False)
    for i, (ax, g) in enumerate(zip(axs.flat, pre_groups)):
        sub = co[co[pre_col] == g].dropna(subset=[post_col, f'{post_col}_peer'])
        m = cotarget_matrix(sub, post_col, post_order)
        last_in_col, first_col = i + ncol >= len(pre_groups), i % ncol == 0
        sns.heatmap(m, ax=ax, cmap='Oranges', vmin=0, vmax=max(m.values.max(), 1e-9), cbar=False, square=True,
                    xticklabels=tick_labels if last_in_col else False, yticklabels=tick_labels if first_col else False)
        ax.set_title(f'{g}\nn={len(sub)} pairs, max {m.values.max():.2f}', fontsize=7, loc='left')
        ax.tick_params(labelsize=6, length=0)
        ax.set_xlabel(''); ax.set_ylabel('')
    for ax in axs.flat[len(pre_groups):]: ax.axis('off')
    fig.suptitle(f'{title}\nrows/cols: postsynaptic group; colour: fraction of co-target pairs (per-panel scale)', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    return fig

ct_short = [nm(c) for c in ct_order]
plot_cotarget_panels(co, 'pre_ct', 'post_ct', ct_short, ct_short, 'Co-targeting by presynaptic celltype')

name_to_id = {v: k for k, v in block_names.items()}
plot_cotarget_panels(co, 'pre_fam', 'post_fam', blocks, blocks, f'{nice_name[MODEL]}: co-targeting by presynaptic block (ticks = block id)',
                     tick_labels=[name_to_id[b] for b in blocks])

#%% how well does a grouping explain co-targeting? each co-target pair is classed by where its two targets sit
# relative to the presynaptic neuron's own group. The first two classes are pairs whose targets share a group
# ('explained'); their sum is compared with what independent target choice would give (sum of squared target shares).
CAT = ['both in own group', 'both in one other group', 'own + other group', 'two different other groups']
cat_col = dict(zip(CAT, ['#2b6cb0', '#9ecae1', '#f0a35e', '#fbe3cc']))

def cotarget_classes(co, targets, pre_col, post_col, pre_order):
    ''' rows = presynaptic groups in pre_order plus a pooled 'all' row; columns = fraction of co-target pairs per class,
    expected shared-group fraction under independent targets, and the number of pairs '''
    c = co.dropna(subset=[pre_col, post_col, f'{post_col}_peer'])
    own_a, own_b = c[post_col] == c[pre_col], c[f'{post_col}_peer'] == c[pre_col]
    same = c[post_col] == c[f'{post_col}_peer']
    cls = np.select([own_a & own_b, same, own_a | own_b], CAT[:3], default=CAT[3])
    counts = pd.crosstab(c[pre_col], cls).reindex(index=pre_order, columns=CAT, fill_value=0)
    counts.loc['all'] = counts.sum()
    t = targets[targets.cid.isin(c.cid)].dropna(subset=[pre_col, post_col])  # same connectors as the pairs (>= 2 targets)
    expected = t.groupby(pre_col)[post_col].apply(lambda s: (s.value_counts(normalize=True) ** 2).sum()).reindex(pre_order)
    n = counts.sum(axis=1)
    expected['all'] = (expected * n[pre_order]).sum() / n[pre_order].sum()
    out = counts.div(n, axis=0)
    out['expected shared'], out['n_pairs'] = expected, n
    return out

def plot_cotarget_classes(frac, ax, title):
    y = np.arange(len(frac))
    left = np.zeros(len(frac))
    for k in CAT:
        ax.barh(y, frac[k], left=left, color=cat_col[k], height=0.8, label=k)
        left += frac[k].values
    ax.scatter(frac['expected shared'], y, marker='|', color='k', s=120, zorder=3, label='shared-group fraction expected\nfrom independent targets')
    for yi, nn in zip(y, frac['n_pairs']):
        ax.text(1.01, yi, f'{nn:,.0f}', va='center', fontsize=7, color='grey')
    ax.set_yticks(y)
    ax.set_yticklabels(frac.index, fontsize=8)
    ax.axhline(len(frac) - 1.5, color='#ccc', lw=0.8)  # separate the pooled row
    ax.set(xlim=(0, 1), ylim=(len(frac) - 0.5, -0.5), xlabel='fraction of co-target pairs')
    ax.set_title(title, loc='left')

cls_ct = cotarget_classes(co, ex, 'pre_ct', 'post_ct', ct_short)
cls_blk = cotarget_classes(co, ex, 'pre_fam', 'post_fam', blocks)
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
plot_cotarget_classes(cls_ct, axs[0], 'by celltype')
plot_cotarget_classes(cls_blk, axs[1], f'by block ({nice_name[MODEL]})')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(0.02, -0.02), ncol=5, frameon=False, fontsize=8)
fig.suptitle('Where do the two targets of a co-target pair sit relative to the presynaptic group? (grey: n pairs)', x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.05, 1, 1))
print('shared-group fraction (observed vs expected), pooled over all pairs:')
for name, f in [('celltype', cls_ct), ('block', cls_blk)]:
    print(f"  {name}: {f.loc['all', CAT[:2]].sum():.2f} vs {f.loc['all', 'expected shared']:.2f}")

#%% permutation null for shared-group co-targeting: within each presynaptic neuron, shuffle its targets across its
# connectors (connector sizes and each neuron's target set are kept), recompute the fraction of co-target pairs whose
# two targets share a group, pool by presynaptic group. Compared with the observed value and the independence null above.
N_PERM = 100
rng = np.random.default_rng(0)
exm = ex[ex.cid.isin(co.cid)].sort_values('presynaptic_to').reset_index(drop=True)  # connectors with >= 2 targets, grouped by neuron
r = exm[['cid', 'pos']].reset_index()
pr = r.merge(r, on='cid', suffixes=('_a', '_b')).query('pos_a < pos_b')
ia, ib = pr['index_a'].values, pr['index_b'].values  # row indices of the two targets of every co-target pair
neuron = pd.factorize(exm['presynaptic_to'])[0]      # non-decreasing because exm is sorted by neuron

def perm_shared(exm, ia, ib, pre_col, post_col, order, n_perm=N_PERM, rng=rng):
    ''' observed and permuted shared-group fraction per presynaptic group in order, plus a pooled 'all' row '''
    pre = pd.Categorical(exm[pre_col], categories=order).codes[ia]  # -1 = presynaptic group unknown
    post = pd.Categorical(exm[post_col], categories=order).codes
    ng = len(order)
    def shared_frac(codes):
        a, b = codes[ia], codes[ib]
        ok = (a >= 0) & (b >= 0) & (pre >= 0)
        num, den = np.bincount(pre[ok & (a == b)], minlength=ng), np.bincount(pre[ok], minlength=ng)
        with np.errstate(invalid='ignore'):
            return np.r_[num / den, num.sum() / den.sum()]
    obs = shared_frac(post)
    perms = np.empty((n_perm, ng + 1))
    for k in range(n_perm):
        perms[k] = shared_frac(post[np.lexsort((rng.random(len(post)), neuron))])  # sort by neuron then random = shuffle within neuron
    return pd.DataFrame({'observed': obs, 'perm_mean': perms.mean(0), 'perm_lo': np.percentile(perms, 2.5, axis=0),
                         'perm_hi': np.percentile(perms, 97.5, axis=0), 'z': (obs - perms.mean(0)) / perms.std(0)},
                        index=list(order) + ['all'])

perm_ct = perm_shared(exm, ia, ib, 'pre_ct', 'post_ct', ct_short)
perm_blk = perm_shared(exm, ia, ib, 'pre_fam', 'post_fam', blocks)

def plot_perm_null(res, expected, ax, title):
    y = np.arange(len(res))
    ax.hlines(y, res['perm_lo'], res['perm_hi'], color='#c8c8c8', lw=5, label=f'permutation null, 95% range ({N_PERM} shuffles)')
    ax.scatter(res['perm_mean'], y, color='#666', s=12, zorder=3, label='permutation mean')
    ax.scatter(expected.reindex(res.index), y, marker='|', color='k', s=120, zorder=3, label='independence null (squared target shares)')
    ax.scatter(res['observed'], y, color='#2b6cb0', s=45, zorder=4, label='observed')
    ax.set_yticks(y)
    ax.set_yticklabels(res.index, fontsize=8)
    ax.axhline(len(res) - 1.5, color='#ccc', lw=0.8)
    ax.set(xlim=(0, 1), ylim=(len(res) - 0.5, -0.5), xlabel='fraction of co-target pairs whose targets share a group')
    ax.set_title(title, loc='left')

fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
plot_perm_null(perm_ct, cls_ct['expected shared'], axs[0], 'by celltype')
plot_perm_null(perm_blk, cls_blk['expected shared'], axs[1], f'by block ({nice_name[MODEL]})')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(0.02, -0.02), ncol=4, frameon=False, fontsize=8)
fig.suptitle('Shared-group co-targeting: observed vs within-neuron permutation of targets across connectors', x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.05, 1, 1))
print('pooled shared-group fraction: observed | permutation mean [95% range] | z')
for name, res in [('celltype', perm_ct), ('block', perm_blk)]:
    a = res.loc['all']
    print(f"  {name}: {a.observed:.3f} | {a.perm_mean:.3f} [{a.perm_lo:.3f}, {a.perm_hi:.3f}] | z = {a.z:.1f}")

#%% multiplicity: the same postsynaptic neuron occurring more than once at one connector of a presynaptic neuron.
# unit = link (connector, target neuron); n = how many times the target occurs there (1 = single, >= 2 = multiple)
from scipy.stats import fisher_exact
links = ex.groupby(['cid', 'presynaptic_to', 'postsynaptic_to']).agg(
    n=('pos', 'size'), pre_ct=('pre_ct', 'first'), post_ct=('post_ct', 'first'),
    pre_fam=('pre_fam', 'first'), post_fam=('post_fam', 'first')).reset_index()
print(f'{len(links):,} links at {links.cid.nunique():,} connectors; {(links.n >= 2).mean():.1%} of links repeat the target, '
      f'{links.groupby("cid").n.max().ge(2).mean():.1%} of connectors have at least one repeated target')

def multiplicity_overview(links, pre_col, order):
    ''' per presynaptic group (+ pooled 'all'): fraction of links whose target occurs twice / 3+ times, and n links '''
    l = links.dropna(subset=[pre_col])
    g = l.groupby(pre_col)
    out = pd.DataFrame({'twice': g.n.apply(lambda s: (s == 2).mean()), '3+ times': g.n.apply(lambda s: (s >= 3).mean()),
                        'n_links': g.size()}).reindex(order)
    out.loc['all'] = [(l.n == 2).mean(), (l.n >= 3).mean(), len(l)]
    return out

def multiplicity_within_between(links, pre_col, post_col, order):
    ''' per presynaptic group (+ 'all'): multiple-link rate for targets in the same group (within) vs another group
    (between), link counts, their ratio and a Fisher exact p-value. Links whose target has no group are dropped. '''
    l = links.dropna(subset=[pre_col, post_col])
    within, multi = (l[pre_col] == l[post_col]), (l.n >= 2)
    rows = {}
    for grp, m in [(g, l[pre_col] == g) for g in order] + [('all', pd.Series(True, index=l.index))]:
        w, b = m & within, m & ~within
        table = [[(multi & w).sum(), (~multi & w).sum()], [(multi & b).sum(), (~multi & b).sum()]]
        rows[grp] = dict(within=multi[w].mean() if w.any() else np.nan, between=multi[b].mean() if b.any() else np.nan,
                         n_within=w.sum(), n_between=b.sum(), p=fisher_exact(table)[1] if w.any() and b.any() else np.nan)
    out = pd.DataFrame(rows).T.astype(float)
    out['ratio'] = out['within'] / out['between']
    return out

def hbars(ax, df, cols, colors, title, xlabel, n_cols, stacked=False):
    ''' horizontal bars per row of df: stacked segments or side-by-side groups; grey text = counts from n_cols '''
    y = np.arange(len(df))
    if stacked:
        left = np.zeros(len(df))
        for c, col in zip(cols, colors):
            ax.barh(y, df[c].fillna(0), left=left, height=0.8, color=col, label=c)
            left += df[c].fillna(0).values
    else:
        h = 0.8 / len(cols)
        for k, (c, col) in enumerate(zip(cols, colors)):
            ax.barh(y + (k - (len(cols) - 1) / 2) * h, df[c].fillna(0), height=h, color=col, label=c)
    xmax = ax.get_xlim()[1]
    for yi, (_, r) in zip(y, df.iterrows()):
        ax.text(xmax * 1.01, yi, ' / '.join(f'{r[c]:,.0f}' for c in n_cols), va='center', fontsize=7, color='grey')
    ax.set_yticks(y)
    ax.set_yticklabels(df.index, fontsize=8)
    ax.axhline(len(df) - 1.5, color='#ccc', lw=0.8)
    ax.set(ylim=(len(df) - 0.5, -0.5), xlabel=xlabel)
    ax.set_title(title, loc='left')

# overview: how often does a presynaptic group's link repeat its target
mo_ct, mo_blk = multiplicity_overview(links, 'pre_ct', ct_short), multiplicity_overview(links, 'pre_fam', blocks)
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
hbars(axs[0], mo_ct, ['twice', '3+ times'], ['#9ecae1', '#2b6cb0'], 'by presynaptic celltype', 'fraction of links with a repeated target', ['n_links'], stacked=True)
hbars(axs[1], mo_blk, ['twice', '3+ times'], ['#9ecae1', '#2b6cb0'], f'by presynaptic block ({nice_name[MODEL]})', 'fraction of links with a repeated target', ['n_links'], stacked=True)
for ax in axs: ax.axvline(mo_ct.loc['all', ['twice', '3+ times']].sum(), color='k', lw=0.8, ls='--')
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(0.02, -0.02), ncol=2, frameon=False, fontsize=8)
fig.suptitle('Multiplicity: target occurring more than once at one connector (grey: n links; dashed: overall rate)', x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.05, 1, 1))

# within vs between: is multiplicity more common when the target is in the presynaptic neuron's own group
mw_ct = multiplicity_within_between(links, 'pre_ct', 'post_ct', ct_short)
mw_blk = multiplicity_within_between(links, 'pre_fam', 'post_fam', blocks)
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
hbars(axs[0], mw_ct, ['within', 'between'], ['#2b6cb0', '#f0a35e'], 'by presynaptic celltype (within = same celltype)', 'fraction of links with a repeated target', ['n_within', 'n_between'])
hbars(axs[1], mw_blk, ['within', 'between'], ['#2b6cb0', '#f0a35e'], f'by presynaptic block (within = same block, {nice_name[MODEL]})', 'fraction of links with a repeated target', ['n_within', 'n_between'])
fig.legend(*axs[0].get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(0.02, -0.02), ncol=2, frameon=False, fontsize=8)
fig.suptitle('Multiplicity for targets in the same group vs another group (grey: n links within / between)', x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.05, 1, 1))
print('multiplicity within vs between, pooled:')
for name, t in [('celltype', mw_ct), ('block', mw_blk)]:
    a = t.loc['all']
    print(f"  {name}: within {a['within']:.3f} vs between {a['between']:.3f} (ratio {a['ratio']:.2f}, Fisher p = {a['p']:.1e})")  # brackets: Series.between is a method

# %%
