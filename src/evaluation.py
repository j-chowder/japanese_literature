import numpy as np
from collections import Counter
from itertools import combinations

class Evaluation:
    
    def __init__(self, topic_words, tokenized_docs):
        self.topic_words = topic_words
        self.tokenized_docs = tokenized_docs
        
    def build_topic_vocab(self, topic_words, top_k=10):
            topics_trimmed = [tw[:top_k] for tw in topic_words]
            vocab = sorted(set(w for tw in topics_trimmed for w in tw))
            word_idx = {w:i for i, w in enumerate(vocab)}
            topics_idx = [[word_idx[w] for w in tw if w in word_idx][:top_k] for tw in topics_trimmed]
            return vocab, word_idx, topics_idx
        
    def window_cooc_counts(self, tokenized_docs, word_idx, window_size=20, stride=None):
        if stride is None:
            stride = max(1, window_size // 2) # half-window stride

        n = len(word_idx)
        word_counts = np.zeros(n, dtype=np.int64)
        pair_counts = Counter() 
        total_windows = 0

        for doc in tokenized_docs:
            l = len(doc)
            pos_idx = [word_idx[token] for token in doc if token in word_idx]

            if not pos_idx: # if no vocab tokens
                for start in range(0, l, stride):
                    total_windows += 1
                continue

            for start in range(0, l, stride):
                win = doc[start:min(l, start+window_size)]
                if not win:
                    total_windows += 1 
                    continue

                idxs = sorted(set(word_idx[t] for t in win if t in word_idx))

                if idxs:
                    word_counts[idxs] += 1 
                    for a, b in combinations(idxs, 2):
                        pair_counts[(a, b)] += 1
                total_windows += 1

        return word_counts, pair_counts, total_windows
    
    def compute_npmi(self, word_counts, pair_counts, total_windows, eps=1e-12, clip_negative=True):

        Pw = word_counts / total_windows

        if not pair_counts:
            # no cocurrences
            return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float), Pw
        
        # convert pair counts to arrays
        ij = np.fromiter((i for (i, _) in pair_counts.keys()), dtype=int, count=len(pair_counts))
        jj = np.fromiter((j for (_, j) in pair_counts.keys()), dtype=int, count=len(pair_counts))

        c_ij = np.fromiter(pair_counts.values(), dtype='float64', count=len(pair_counts))

        p_ij = c_ij / total_windows

        valid_mask = (p_ij > 0) & (Pw[ij] > 0) & (Pw[jj] > 0)
        if not np.any(valid_mask):
            return np.array([], dtype=int), np.array([], dtype=int), np.array([], dtype=float), Pw

        with np.errstate(divide='ignore'):
            pmi = np.log((p_ij + eps) / ((Pw[ij] * Pw[jj]) + eps))
            denom = -np.log(p_ij + eps)
        npmi = pmi / denom

        if clip_negative:
            npmi = np.maximum(npmi, 0.0)

        return ij, jj, npmi, Pw

    def topic_cv(self, ij, jj, npmi_vals, n, topics_idx):
        """
        Builds a npmi submatrix for each topic --> computes cosine similarity between context vectors --> return average.
        """
        rows = {i:{} for i in range(n)}

        for a, b, v in zip(ij, jj, npmi_vals):
            rows[a][b] = v
            rows[b][a] = v 

        def cosine(u,v):
            nu = np.linalg.norm(u); nv = np.linalg.norm(v)
            if nu == 0 or nv == 0:
                return 0.0
            return float(u @ v / (nu * nv))
        
        
        per_topic = []

        for idxs in topics_idx:
            m = len(idxs)
            if m < 2:
                per_topic.append(0.0)
                continue

            # context vectors

            ctx = np.zeros((m, m), dtype='float16')
            pos_map = {w:k for k, w in enumerate(idxs)}
            for rpos, wi in enumerate(idxs):
                ri = rows[wi]

                for wj, v in ri.items():
                    if wj in pos_map:
                        ctx[rpos, pos_map[wj]] = v
            
            sims = []

            for a in range(m):
                for b in range(a + 1, m):
                    sims.append(cosine(ctx[a], ctx[b]))
            per_topic.append(float(np.mean(sims)) if sims else 0.0)

        global_score = float(np.mean(per_topic) if per_topic else 0.0)

        return global_score, per_topic
        
    def get_cv_score(self, **kwargs):
            vocab, word_idx, topics_idx = self.build_topic_vocab(self.topic_words, **kwargs)
            print('doing window cooc')
            word_counts, pair_counts, total_windows = self.window_cooc_counts(self.tokenized_docs, word_idx, **kwargs)
            print('doing npmi')
            ij, jj, npmi_vals, Pw = self.compute_npmi(word_counts, pair_counts, total_windows)
            print('doing cv')
            global_cv, topic_cvs = self.topic_cv(ij, jj, npmi_vals, len(vocab), topics_idx)  
            
            return global_cv, topic_cvs
        
    def topic_diversity(self, k=10):
        all_words = [word for topic in self.topic_words for word in topic]
        unique = set(all_words)
        return len(unique) / len(all_words)
    
    def geo_mean(self, cv, div, alpha):
        return np.power(cv, alpha) * np.power(div, 1 - alpha)
    
    def get_metrics(self, k=10, alpha=0.7, **kwargs):
        global_cv, topic_cvs = self.get_cv_score(**kwargs)
        div = self.topic_diversity(k)
        
        return {
            'global': global_cv,
            'topics': topic_cvs,
            'diversity': div,
            'geo': self.geo_mean(global_cv, div, alpha)
        }
    
        
        
         
    
    
    
        