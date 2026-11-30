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
d = pd.read_csv('data_mohammad/202610_fullmodel/details_with_labels.csv', index_col=0)
# rename chains to just numbers 
chain_cols = [c for c in d.columns if c.startswith('chain')]
d.rename(columns={c_name: c_num for c_name, c_num in zip(chain_cols, np.arange(len(chain_cols)))}, inplace=True)
# non hypergraph models
flat_cols = ['Leiden', 'Spectral']
chain_cols = np.arange(len(chain_cols))

# connectome data 
sens = pd.read_csv('init_data/sensory_neurons.csv')
sens['skids'] = sens['skids'].apply(ast.literal_eval)
skid_to_sens = {}
for mod, skids in zip(sens['modality'], sens['skids']):
    for skid in skids:
        skid_to_sens[skid] = mod
con = pd.read_csv('init_data/connector_details2025.csv', usecols=['presynaptic_to', 'postsynaptic_to'])
con['postsynaptic_to'] = con['postsynaptic_to'].apply(ast.literal_eval)

#%%
names = pd.read_csv('init_data/skid_to_name_wMB.csv')
names['skid'] = names['skid'].astype(int)
skid_to_name = dict(zip(names['skid'], names['name']))

skidhemi = pd.read_csv('init_data/skid_hemisphere.csv')
skidhemi['skid'] = skidhemi['skid'].astype(int)
skid_to_hemi = dict(zip(skidhemi['skid'], skidhemi['hemisphere']))
d['hemi'] = d['skeleton_id'].map(skid_to_hemi)

#%% add more metadata to d 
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

# get size of each block in each chain
raw_block_size = d[chain_cols].nunique().to_dict()
block_size_threshold = 3
n_blocks_above_thresh = {c: (d[c].value_counts() >= block_size_threshold).sum() for c in chain_cols}

raw_nonhyper = {c: d[c].nunique() for c in flat_cols}
nonhyper_above_thresh = {c: (d[c].value_counts() >= block_size_threshold).sum() for c in flat_cols}

# plot raw and effective dimensionality overview 
fig, ax = plt.subplots(figsize=(5, 5))
sns.stripplot(x=[0]*len(chain_cols), y=[raw_block_size[c] for c in chain_cols])
sns.stripplot(x=[1]*len(chain_cols), y=[n_blocks_above_thresh[c] for c in chain_cols])
sns.barplot(x=[0, 1], y=[np.mean([raw_block_size[c] for c in chain_cols]), np.mean([n_blocks_above_thresh[c] for c in chain_cols])], ax=ax, color='lightgray', alpha=0.3, errorbar='sd')
ax.set_xticks([0, 1])
ax.set_xticklabels(['Raw', f'>= {block_size_threshold} neurons'])
ax.set_ylim(0, 17)
ax.set_ylabel('Number of blocks')

#%% block matching?? 
# for each neuron - examine how often it gets matched with other neurons in the same block across chains
# co[i, j] = fraction of chains in which neurons i and j share a block (label-invariant, no block matching needed)
n_neur = len(d)
co_raw = np.zeros((n_neur, n_neur))
for c in chain_cols:
    lab, _ = pd.factorize(d[c])  # NaN -> -1
    ok = lab >= 0
    H = csr_matrix((np.ones(ok.sum()), (np.flatnonzero(ok), lab[ok])), shape=(n_neur, lab.max() + 1))
    co_raw += (H @ H.T).toarray()
co = co_raw.copy()
co /= len(chain_cols)
co = pd.DataFrame(co, index=d.index, columns=d.index)

# per-neuron summaries (self excluded)
recc_threshold = 0.9 # threshold of proportion of chains neurons have to be in a block together with to be considered stable 
co_ns = co.values.copy()
np.fill_diagonal(co_ns, 0)
d['n_partners_any'] = (co_ns > 0).sum(1)  # ever shared a block with
d['n_partners_stable'] = (co_ns >= recc_threshold).sum(1)  # share a block in >=90% of chains
# consistency: pick a random (chain, block-mate) pair -> expected fraction of chains they're together. 1 = same partners every chain
d['partner_consistency'] = (co_ns ** 2).sum(1) / co_ns.sum(1)
print(d['partner_consistency'].describe())

# top recurring partners for any given neuron
def top_partners(i, k=10):
    return co.loc[i].drop(i).nlargest(k).to_frame('co').join(d['celltype'])

#%% co heatmaps for subgroups 
cross_co = co.copy()
cross_co.columns = d['skeleton_id']
cross_co.index = d['skeleton_id']

row_ct = ['PNs']
col_ct = ['PNs']

for hemi in ['left', 'right']:
    row_ids = d[(d['celltype'].isin(row_ct)) & (d['hemi'] == hemi)]['skeleton_id']
    col_ids = d[(d['celltype'].isin(col_ct)) & (d['hemi'] == hemi)]['skeleton_id']
    # sort by alphabetical order of neuron names
    row_ids = sorted(row_ids, key=lambda skid: skid_to_name[skid])
    col_ids = sorted(col_ids, key=lambda skid: skid_to_name[skid])
    cross_co_sub = cross_co.loc[row_ids, col_ids]
    fig, ax = plt.subplots(figsize=(6, 6))
    sns.heatmap(cross_co_sub, cmap='magma', ax=ax, yticklabels=1, xticklabels=1)
    ax.set_yticklabels([skid_to_name[skid] for skid in row_ids], rotation=0)
    ax.set_xticklabels([skid_to_name[skid] for skid in col_ids], rotation=90)



#%% plot co-assignment matrix, ordered by consensus clustering
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

Z = linkage(squareform(1 - co.values, checks=False), method='average')
ct_pal = dict(zip(d.celltype.unique(), sns.color_palette('tab20', d.celltype.nunique())))
g = sns.clustermap(co, row_linkage=Z, col_linkage=Z, cmap='viridis', vmin=0, vmax=1,
                   row_colors=d.celltype.map(ct_pal), xticklabels=False, yticklabels=False,
                   figsize=(10, 10), cbar_kws={'label': 'fraction of chains co-assigned'})
g.ax_heatmap.set(xlabel='', ylabel='')

# consensus blocks: cut the tree where neurons are co-assigned in >= 50% of chains on average
d['consensus'] = fcluster(Z, t=0.5, criterion='distance')
print(d['consensus'].value_counts())
print(f'Unique consensus blocks: {d['consensus'].nunique()}')

#%% get some consensus cluster consistency value 
consensus_consistency = d.groupby('consensus')['partner_consistency'].mean().to_dict()
print(consensus_consistency)

#%% distribution of partner consistency per cell type
fig, ax = plt.subplots(figsize=(6, 8))
order = d.groupby('celltype')['partner_consistency'].median().sort_values().index
sns.boxplot(data=d, y='celltype', x='partner_consistency', order=order, color='lightgray', fliersize=0, ax=ax)
sns.stripplot(data=d, y='celltype', x='partner_consistency', order=order, size=3, alpha=0.5, ax=ax)
ax.set(xlabel='Partner consistency across chains', ylabel='', xlim=(0, 1))
fig.tight_layout()

#%% for consensus blocks - get cell type composition 
consensus_composition = (d.groupby('consensus')['ct_sens'].value_counts(normalize=True)
                         .unstack(fill_value=0).reindex(columns=ct_sens_order, fill_value=0))

# plot the celltype heatmap
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(consensus_composition, cmap='magma', cbar_kws={'label': 'Fraction of cell type'}, ax=ax)
ax.set(xlabel='Cell type', ylabel='Consensus block')
fig.tight_layout()

# and raw values
consensus_counts = (d.groupby('consensus')['ct_sens'].value_counts()
                    .unstack(fill_value=0).reindex(columns=ct_sens_order, fill_value=0))
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(consensus_counts.T, cmap='Greens', fmt='d', cbar_kws={'label': 'Number of cells'}, ax=ax, annot=True, annot_kws={'size': 10}, yticklabels=1, xticklabels=1)
ax.set(xlabel='Consensus block', ylabel='Cell type')
fig.tight_layout()

# only clusters with more than 10 neurons
clusts = d['consensus'].value_counts()[lambda x: x > 10].index
d_cl = d[d['consensus'].isin(clusts)]
consensus_counts = (d_cl.groupby('consensus')['ct_sens'].value_counts()
                    .unstack(fill_value=0).reindex(columns=ct_sens_order, fill_value=0))
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(consensus_counts.T, cmap='Greens', fmt='d', cbar_kws={'label': 'Number of cells'}, ax=ax, annot=True, annot_kws={'size': 10}, yticklabels=1, xticklabels=1)
ax.set(xlabel='Consensus block', ylabel='Cell type')
fig.tight_layout()

#%% recurring family <-> cluster correspondence across chains
# get clusters with more than 10 neurns 
clusts = d['consensus'].value_counts()[lambda x: x > 10].index

# give the consensus clusters manual names - based on previous 
families = pd.DataFrame([
    ('MB core', '1'),
    ('MB feedback/CN', '24'),
    ('Olfactory feedforward', '25'),
    ('PN-LN', '26'),
    ('PN-descending', '34'),
    ('LHN integrator', '33'),
    ('Early sensory–enteric', '7'),
    ('Early sensory–PN-linked', '11'),
    ('Visual', '9'),
    ('Somatomotor1', '14'),
    ('Small-descending', '16'),
    ('Descending1', '17'),
    ('Descending2', '20'),
    ('Somatomotor2', '23'),
    ('RGNs', '28'),
    ('LHN-SEZ', '30'),
], columns=['family', 'consensus'])
families['consensus'] = families['consensus'].astype(int)

families['n_neurons'] = families['consensus'].apply(lambda x: d.groupby('consensus').size().get(x, 0))
families['partner_consistency'] = families['consensus'].apply(lambda x: d.groupby('consensus')['partner_consistency'].mean().get(x, 0))

d['family'] = d.consensus.map(families.set_index('consensus').family)  # NaN for blocks not in families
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

#%% plot B: family composition, sensory order, leading modalities
mpl.rcParams.update({'font.size': 10})


rank_col, grey = ['#4a9eed', '#f28e3c', '#6cc774', '#ec7fb4'], '#d6d6d6'
fig, axs = plt.subplots(len(families), 3, figsize=(9, 0.65 * len(families) + 0.6), gridspec_kw={'width_ratios': [3, 1.3, 1.1]})

def hbar(ax, vals, colors, inside=False):
    x = 0
    for v, c in zip(vals, colors):
        ax.barh(0.65, v, left=x, height=0.45, color=c)
        if inside and v >= 0.1: ax.text(x + v / 2, 0.65, f'{v:.0%}', ha='center', va='center')
        x += v
    ax.set(xlim=(0, 1), ylim=(-0.4, 1)); ax.axis('off')


for i, (f, cid) in enumerate(zip(families.family, families.consensus)):
    g = d[d.consensus == cid]
    ct = g.celltype.value_counts(normalize=True)
    parts = [*ct.iloc[:4].items(), ('other', ct.iloc[4:].sum())]
    hbar(axs[i, 0], [p for _, p in parts], rank_col + [grey])
    t = axs[i, 0].text(0, 0.05, '', fontsize=8, va='center')
    for (k, p), c in zip(parts, rank_col + ['grey']):
        t = axs[i, 0].annotate(f'{k} {p:.0%}  ', xy=(1, 0), xycoords=t, va='bottom', color=c)
    axs[i, 0].text(-0.02, 0.5, f'{f}\n(n={len(g)})', ha='right', va='center')
    o = g.order.value_counts(normalize=True).reindex([1, 2, 3, 4], fill_value=0)
    hbar(axs[i, 1], [*o, 1 - o.sum()], rank_col + [grey], inside=True)
    m = lead.loc[g.index].mean().nlargest(2)
    axs[i, 2].text(0, 0.5, ''.join(f'{k} {v:.0%} \n' for k, v in m.items()), va='center'); axs[i, 2].axis('off')
for a, h in zip(axs[0], ['Cell-type composition', 'Sensory order', 'Leading modalities']): a.set_title(h, loc='left',  color='grey')
fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(rank_col, ['1st', '2nd', '3rd', '4th'])], loc='lower left', ncol=4, frameon=False, title='Sensory order', alignment='left')
fig.subplots_adjust(left=0.16, right=0.98, top=0.95, bottom=0.06, hspace=0.3, wspace=0.08)
plt.show()
#%%
#%% connectivity partners per family: every postsynaptic_to entry is a target occurrence (repeats kept)
ct_all = pd.read_csv('init_data/neuron_details_with_nt.csv').set_index('skeleton_id').celltype
nm = lambda c: {'sensories': 'sensory', 'PNs-somato': 'PN-somato', 'MB-FBNs': 'FBN'}.get(c, c.rstrip('s'))
d['family'] = d.consensus.map(families.set_index('consensus').family)  # NaN for blocks not in families
skid_fam = d.set_index('skeleton_id').family
ex = con.reset_index(names='cid').explode('postsynaptic_to').dropna().astype(int)
ex['pos'] = ex.groupby('cid').cumcount()
ex['pre_ct'], ex['post_ct'] = ex.presynaptic_to.map(ct_all).map(nm, na_action='ignore'), ex.postsynaptic_to.map(ct_all).map(nm, na_action='ignore')
ex['pre_fam'], ex['post_fam'] = ex.presynaptic_to.map(skid_fam), ex.postsynaptic_to.map(skid_fam)
pp = ex.merge(ex[['cid', 'pos', 'post_ct']], on='cid', suffixes=('', '_peer')).query('pos != pos_peer').dropna(subset=['post_ct', 'post_ct_peer'])

THRESH = 0.1  # show every category making up > THRESH of that family's column
def top(s): v = s.dropna().value_counts(normalize=True); return [f'{k} {p:.0%}' for k, p in v[v > THRESH].items()]
part = pd.DataFrame({f: {
    'Consists of': top(d[d.family == f].celltype.map(nm)),
    'Targeted by': top(ex[ex.post_fam == f].pre_ct),
    'Targets': top(ex[ex.pre_fam == f].post_ct),
    'Outgoing co-target pairs': top(pp[(pp.pre_fam == f) & (pp.pos < pp.pos_peer)][['post_ct', 'post_ct_peer']].apply(lambda r: ' + '.join(sorted(r)), axis=1)),
    'Incoming source → peer': top(pp[pp.post_fam == f].dropna(subset='pre_ct').pipe(lambda x: x.pre_ct + ' → ' + x.post_ct_peer)),
} for f in families.family}).T

#%% plot C: partner table
chip_col = dict(zip(part.columns, ['#eeeeee', '#dbeafe', '#fde4d6', '#dcf2e3', '#fbe0ea']))
L = 0.45  # line spacing for stacked chips
nrow = part.map(len).max(1).clip(lower=1)
y0 = np.r_[0, np.cumsum(L * nrow + 0.4)]  # row tops, height grows with stacked chips
fig, ax = plt.subplots(figsize=(14, 0.6 * y0[-1] + 1))
xs = [0, 0.17, 0.31, 0.45, 0.59, 0.79]
for i, (f, r) in enumerate(part.iterrows()):
    ax.text(0, y0[i], f, va='bottom')
    for x, c in zip(xs[1:], part.columns):
        for j, item in enumerate(r[c]):
            ax.text(x, y0[i] + L * j, item, va='bottom', bbox=dict(boxstyle='round,pad=0.3', fc=chip_col[c], ec='none'))
    ax.axhline(y0[i + 1] - 0.6, color='#eee', lw=0.8)
for x, h in zip(xs, ['Family', *part.columns]): ax.text(x, -0.7, h, color='grey',  va='bottom')
ax.set(xlim=(0, 1), ylim=(y0[-1], -0.9)); ax.axis('off')
# add threshold as text at the bottom 
ax.text(0, y0[-1] + 0.2, f'Threshold for inclusion: {THRESH:.0%}', color='grey', va='bottom', fontsize=12)
fig.tight_layout()
plt.show()
# %% comparison with flat results 

# and raw values
consensus_counts = (d.groupby('Leiden')['ct_sens'].value_counts()
                    .unstack(fill_value=0).reindex(columns=ct_sens_order, fill_value=0))
fig, ax = plt.subplots(figsize=(8, 5))
sns.heatmap(consensus_counts.T, cmap='Greens', fmt='', cbar_kws={'label': 'Number of cells'}, ax=ax, annot=consensus_counts.T.replace(0, ''), annot_kws={'size': 10}, yticklabels=1, xticklabels=1)
ax.set(xlabel='Block', ylabel='Cell type')
ax.set_title('Leiden')
fig.tight_layout()

consensus_counts = (d.groupby('Spectral')['ct_sens'].value_counts()
                    .unstack(fill_value=0).reindex(columns=ct_sens_order, fill_value=0))
fig, ax = plt.subplots(figsize=(8, 5))
sns.heatmap(consensus_counts.T, cmap='Greens', fmt='', cbar_kws={'label': 'Number of cells'}, ax=ax, annot=consensus_counts.T.replace(0, ''), annot_kws={'size': 10}, yticklabels=1, xticklabels=1)
ax.set(xlabel='Block', ylabel='Cell type')
ax.set_title('Spectral')
fig.tight_layout()

# %%
