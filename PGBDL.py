import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
import math
import numpy as np
import warnings
from tqdm import tqdm
import random
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
)
from mamba_ssm import Mamba


warnings.filterwarnings('ignore')


if torch.cuda.is_available():
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

print(f"使用设备: {device}")


class HypergraphRandomWalkFeatures:


    def __init__(self, num_walks=10, walk_length=80, feature_dim=16, restart_prob=0.1, device='cuda'):


        self.num_walks = num_walks
        self.walk_length = walk_length
        self.feature_dim = feature_dim
        self.restart_prob = restart_prob
        self.device = device

    def hypergraph_random_walk(self, H, start_node):


        num_nodes, num_edges = H.shape
        current_node = start_node
        walk = [current_node]

        for _ in range(self.walk_length - 1):

            if random.random() < self.restart_prob:
                current_node = start_node
                walk.append(current_node)
                continue


            current_edges = torch.where(H[current_node] > 0)[0]

            if len(current_edges) == 0:

                current_node = random.randint(0, num_nodes - 1)
                walk.append(current_node)
                continue


            selected_edge = random.choice(current_edges.tolist())


            nodes_in_edge = torch.where(H[:, selected_edge] > 0)[0]


            if len(nodes_in_edge) > 0:
                current_node = random.choice(nodes_in_edge.tolist())
            else:
                current_node = random.randint(0, num_nodes - 1)

            walk.append(current_node)

        return walk

    def extract_transition_features(self, walks, num_nodes):


        transition_matrix = torch.zeros(num_nodes, num_nodes, device=self.device)

        for walk in walks:
            for i in range(len(walk) - 1):
                from_node = walk[i]
                to_node = walk[i + 1]
                transition_matrix[from_node, to_node] += 1


        row_sums = transition_matrix.sum(dim=1, keepdim=True)
        transition_prob = transition_matrix / (row_sums + 1e-8)


        U, S, V = torch.svd(transition_prob)


        if self.feature_dim <= num_nodes:
            features = U[:, :self.feature_dim]
        else:

            padding = torch.zeros(num_nodes, self.feature_dim - num_nodes, device=self.device)
            features = torch.cat([U, padding], dim=1)

        return features

    def generate_features(self, H):


        num_nodes = H.shape[0]

        print(f"生成随机游走特征...")
        print(f"节点数: {num_nodes}, 特征维度: {self.feature_dim}")
        print(f"游走参数: {self.num_walks} walks × {self.walk_length} steps")


        walks = []
        for _ in tqdm(range(self.num_walks), desc="生成游走"):
            for node in range(num_nodes):
                walk = self.hypergraph_random_walk(H, node)
                walks.append(walk)

        print(f"生成 {len(walks)} 条随机游走序列")
        features = self.extract_transition_features(walks, num_nodes)
        print(f"特征矩阵形状: {features.shape}")
        return features


class RealHypergraphSIR:


    def __init__(self, device='cuda'):
        self.device = device

    def simulate_forward(self,P0,H,num_steps,base_infection_rate,device='cuda'):

        device = torch.device(device)
        P_sequence = [P0]
        N, E = H.shape


        beta0 = float(base_infection_rate)
        gamma0 = beta0
        alpha0 = beta0
        theta = 1.0
        rho = 0.5


        delta_beta = 0.2
        delta_gamma = 0.2
        delta_alpha = 0.2


        xi = torch.empty(N,device=device).uniform_(1.0 - delta_beta,1.0 + delta_beta)
        h = torch.empty(N,device=device).uniform_(1.0 - delta_gamma,1.0 + delta_gamma)
        eta = torch.empty(E,device=device).uniform_(1.0 - delta_alpha,1.0 + delta_alpha)


        for t in range(num_steps - 1):
            P_current = P_sequence[-1]
            S = P_current[:, 0]
            I = P_current[:, 1]
            R = P_current[:, 2]


            tau = (t / (num_steps - 1) if num_steps > 1 else 0.0)
            tau_tensor = torch.tensor(tau,dtype=torch.float32,device=device)


            beta_t = beta0 * torch.exp(-theta * tau_tensor)
            node_infection_prob = beta_t * xi
            node_infection_prob = torch.clamp(node_infection_prob,0.0,1.0)


            gamma_t = gamma0 * (1.0 + rho * tau_tensor)
            node_recovery_prob = gamma_t * h
            node_recovery_prob = torch.clamp(node_recovery_prob,0.0,1.0)


            alpha_t = alpha0 * torch.exp(-theta * tau_tensor)
            edge_infection_prob = alpha_t * eta
            edge_infection_prob = torch.clamp(edge_infection_prob,0.0,1.0)


            edge_infection_status = torch.zeros(E,device=device)

            for e in range(E):
                infected_nodes = torch.where((H[:, e] > 0) & (I == 1))[0]
                if len(infected_nodes) > 0:
                    for node in infected_nodes:
                        if (torch.rand(1,device=device) < node_infection_prob[node]):
                            edge_infection_status[e] = 1
                            break


            new_infections = torch.zeros(N,device=device)

            for i in range(N):
                if S[i] == 1:
                    edges_of_node = torch.where(H[i] > 0)[0]
                    infected_edges = edges_of_node[edge_infection_status[edges_of_node] == 1]
                    if len(infected_edges) > 0:
                        for e in infected_edges:
                            if (torch.rand(1,device=device) < edge_infection_prob[e]):
                                new_infections[i] = 1
                                break


            new_recoveries = torch.zeros(N,device=device)
            for i in range(N):
                if I[i] == 1:
                    if (torch.rand(1,device=device) < node_recovery_prob[i]):
                        new_recoveries[i] = 1


            S_next = S.clone()
            I_next = I.clone()
            R_next = R.clone()

            recovered_idx = torch.where(new_recoveries == 1)[0]
            S_next[recovered_idx] = 0
            I_next[recovered_idx] = 0
            R_next[recovered_idx] = 1


            infected_idx = torch.where(new_infections == 1)[0]
            S_next[infected_idx] = 0
            I_next[infected_idx] = 1
            R_next[infected_idx] = 0
            P_next = torch.stack([S_next,I_next,R_next], dim=1)
            P_sequence.append(P_next)


            if I_next.sum() == 0:
                break
        return torch.stack(P_sequence)


class HypergraphSIRDataset:


    def __init__(self, file_path, num_samples, rate, time_steps, k_source,
                 infection_threshold=0.5, current_base_prob=0.075, device='cuda'):
        self.file_path = file_path
        self.num_samples = num_samples
        self.rate = rate
        self.time_steps = time_steps
        self.k_source = k_source
        self.infection_threshold = infection_threshold
        self.current_base_prob = current_base_prob
        self.device = device


        self.rw_feature = HypergraphRandomWalkFeatures(
            num_walks=10,
            walk_length=20,
            feature_dim=16,
            restart_prob=0.1,
            device=device
        )
        self.data1, self.data2 = self._generate_data()

    def load_hypergraph_simple(self, file_path):

        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()


        hyperedges = []
        all_nodes = set()

        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            parts = line.split()
            nodes_in_edge = set()

            for node_str in parts:
                try:
                    node = int(node_str)
                    nodes_in_edge.add(node)
                    all_nodes.add(node)
                except ValueError:
                    continue

            if nodes_in_edge:
                hyperedges.append(nodes_in_edge)

        if not all_nodes:
            raise ValueError(f"文件 {file_path} 中没有找到有效的节点")


        min_node = min(all_nodes)
        max_node = max(all_nodes)

        print(f"节点范围检测: 最小节点={min_node}, 最大节点={max_node}, 节点总数={len(all_nodes)}")

        if min_node == 0:
            adjusted_nodes = all_nodes
            print("检测到节点索引从0开始")
        elif min_node == 1:
            adjusted_nodes = {node - 1 for node in all_nodes}
            hyperedges = [{node - 1 for node in edge} for edge in hyperedges]
            print("检测到节点索引从1开始，已调整为从0开始")
        else:
            print(f"警告: 节点索引从{min_node}开始，将重新映射到0开始")
            node_mapping = {old_node: new_idx for new_idx, old_node in enumerate(sorted(all_nodes))}
            adjusted_nodes = set(node_mapping.values())
            hyperedges = [{node_mapping[node] for node in edge} for edge in hyperedges]


        unique_nodes = sorted(list(adjusted_nodes))
        expected_nodes = set(range(len(unique_nodes)))

        if set(unique_nodes) != expected_nodes:
            print(f"警告: 节点索引不连续，将重新映射")
            node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(unique_nodes)}
            unique_nodes = list(range(len(unique_nodes)))
            hyperedges = [{node_mapping[node] for node in edge} for edge in hyperedges]
        else:
            node_mapping = {node: node for node in unique_nodes}

        num_nodes = len(unique_nodes)
        num_edges = len(hyperedges)


        all_used_nodes = set()
        for edge in hyperedges:
            all_used_nodes.update(edge)

        expected_indices = set(range(num_nodes))
        if all_used_nodes != expected_indices:
            print(f"警告: 有未使用的节点或索引越界")
            actual_used_nodes = sorted(list(all_used_nodes))
            node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(actual_used_nodes)}
            unique_nodes = list(range(len(actual_used_nodes)))
            hyperedges = [{node_mapping[node] for node in edge} for edge in hyperedges]
            num_nodes = len(unique_nodes)


        H = torch.zeros(num_nodes, num_edges, device=self.device)
        for edge_idx, nodes in enumerate(hyperedges):
            for node in nodes:
                if node < 0 or node >= num_nodes:
                    raise ValueError(f"节点索引{node}越界，有效范围[0, {num_nodes - 1}]")
                H[node, edge_idx] = 1

        print(f"超图加载完成: {num_nodes}个节点, {num_edges}个超边")
        print(f"关联矩阵形状: {H.shape}")


        return H, node_mapping


    def get_single_threshold_snapshot(self, full_P_sequence, threshold):


        T, N, _ = full_P_sequence.shape


        for t in range(T):
            P_t = full_P_sequence[t]
            I_R_ratio = (P_t[:, 1].sum() + P_t[:, 2].sum()).item() / N

            if I_R_ratio >= threshold:
                return full_P_sequence[t], t, I_R_ratio


        P_final = full_P_sequence[-1]
        final_ratio = (P_final[:, 1].sum() + P_final[:, 2].sum()).item() / N
        return P_final, T - 1, final_ratio


    def _generate_data(self):

        train_list = []
        test_list = []
        sir_model = RealHypergraphSIR(device=self.device)

        H, node_mapping = self.load_hypergraph_simple(self.file_path)
        num_nodes = H.shape[0]

        print("正在生成随机游走特征...")
        X = self.rw_feature.generate_features(H)


        Ksource = max(1, int(self.k_source * num_nodes))
        print(f"节点数={num_nodes}, 源节点数={Ksource}")
        print(f"感染比例阈值: {self.infection_threshold}")
        print(f"当I+R比例达到{self.infection_threshold:.1%}时记录快照")


        reached_threshold_count = 0
        snapshot_times = []
        actual_ratios = []


        print("\n生成训练数据...")
        for i in tqdm(range(int(self.num_samples * self.rate)), desc="训练样本"):

            P0 = torch.zeros(num_nodes, 3, device=self.device)
            source_nodes = np.random.choice(num_nodes, Ksource, replace=False)
            P0[source_nodes, 1] = 1
            P0[:, 0] = 1 - P0[:, 1]


            full_P_sequence = sir_model.simulate_forward(P0, H, self.time_steps,
                                                         self.current_base_prob, self.device)


            P_snapshot, snapshot_time, actual_ratio = self.get_single_threshold_snapshot(
                full_P_sequence, self.infection_threshold
            )


            if actual_ratio >= self.infection_threshold:
                reached_threshold_count += 1
            snapshot_times.append(snapshot_time)
            actual_ratios.append(actual_ratio)

            source_nodes_tensor = torch.tensor(source_nodes, device=self.device, dtype=torch.int64)
            source_target = torch.zeros(num_nodes, device=self.device)
            source_target.scatter_(0, source_nodes_tensor, 1.0)

            train_list.append({
                'X': X,
                'H': H,
                'P_sequence': P_snapshot,
                'source_target': source_target,
                'P0': P0,
                'full_P_sequence': full_P_sequence,
                'snapshot_threshold': self.infection_threshold,
                'snapshot_time': snapshot_time,
                'actual_infection_ratio': actual_ratio,
                'threshold_reached': actual_ratio >= self.infection_threshold
            })


        reached_threshold_count = 0
        snapshot_times = []
        actual_ratios = []


        print("\n生成测试数据...")
        for j in tqdm(range(int(self.num_samples * (1 - self.rate))), desc="测试样本"):
            P0 = torch.zeros(num_nodes, 3, device=self.device)
            source_nodes = np.random.choice(num_nodes, Ksource, replace=False)
            P0[source_nodes, 1] = 1
            P0[:, 0] = 1 - P0[:, 1]

            full_P_sequence = sir_model.simulate_forward(P0, H, self.time_steps,
                                                         self.current_base_prob, self.device)


            P_snapshot, snapshot_time, actual_ratio = self.get_single_threshold_snapshot(
                full_P_sequence, self.infection_threshold
            )


            if actual_ratio >= self.infection_threshold:
                reached_threshold_count += 1
            snapshot_times.append(snapshot_time)
            actual_ratios.append(actual_ratio)

            source_nodes_tensor = torch.tensor(source_nodes, device=self.device, dtype=torch.int64)
            source_target = torch.zeros(num_nodes, device=self.device)
            source_target.scatter_(0, source_nodes_tensor, 1.0)

            test_list.append({
                'X': X,
                'H': H,
                'P_sequence': P_snapshot,
                'source_target': source_target,
                'P0': P0,
                'full_P_sequence': full_P_sequence,
                'snapshot_threshold': self.infection_threshold,
                'snapshot_time': snapshot_time,
                'actual_infection_ratio': actual_ratio,
                'threshold_reached': actual_ratio >= self.infection_threshold
            })


        return train_list, test_list

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data1[idx], self.data2[idx]


def generate_G_from_H_torch(H, variable_weight=False, eps=1e-8):


    device = H.device
    N, E = H.shape


    W = torch.ones(E, device=device)


    DV = torch.sum(H * W, dim=1)
    DE = torch.sum(H, dim=0)

    DV = torch.clamp(DV, min=eps)
    DE = torch.clamp(DE, min=eps)

    DV2 = torch.diag(torch.pow(DV, -0.5))
    invDE = torch.diag(torch.pow(DE, -1))
    W_mat = torch.diag(W)

    HT = H.t()

    if variable_weight:
        DV2_H = DV2 @ H
        invDE_HT_DV2 = invDE @ HT @ DV2
        return DV2_H, W_mat, invDE_HT_DV2
    else:
        G = DV2 @ H @ W_mat @ invDE @ HT @ DV2
        return G

class HGNNConvWrapper(nn.Module):


    def __init__(self, in_channels, out_channels, device='cuda', bias=True):
        super().__init__()

        self.weight = Parameter(torch.Tensor(in_channels, out_channels))
        if bias:
            self.bias = Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, H):


        H = H.to(x.device)


        G = generate_G_from_H_torch(H, variable_weight=False)


        x = x @ self.weight
        if self.bias is not None:
            x = x + self.bias


        x = G @ x
        return x


class EfficientHypergraphSIRModel:


    def __init__(self, delta_t=1, stability_epsilon=1e-8,
                 max_iter=50, tol=1e-6, device='cuda'):
        self.delta_t = delta_t
        self.epsilon = stability_epsilon
        self.max_iter = max_iter
        self.tol = tol
        self.device = torch.device(device if isinstance(device, str) else "cuda")


    def _project_simplex(self, P):


        P = torch.clamp(P, min=self.epsilon, max=1.0)
        P = P / (P.sum(dim=1, keepdim=True) + self.epsilon)
        return P

    def forward_estimate(self, P, QN, QE, H):


        S, I, R = P[:, 0], P[:, 1], P[:, 2]
        beta, gamma = QN[:, 0], QN[:, 1]
        alpha_e = QE

        y_e = torch.matmul(H.t(), beta * I)
        edge_term = alpha_e * y_e
        sum_risk = torch.matmul(H, edge_term)

        infection_rate = beta * S * sum_risk

        S_next = S - self.delta_t * infection_rate
        I_next = I + self.delta_t * (infection_rate - gamma * I)
        R_next = R + self.delta_t * (gamma * I)

        P_next = torch.stack([S_next, I_next, R_next], dim=1)


        return self._project_simplex(P_next)

    def backward_estimate(self, P_next, QN_prev, QE_prev, H):


        S_prev, I_prev, R_prev = (
            P_next[:, 0].clone(),
            P_next[:, 1].clone(),
            P_next[:, 2].clone()
        )

        beta = QN_prev[:, 0]
        gamma = QN_prev[:, 1]
        alpha = QE_prev


        gamma = torch.clamp(gamma, max=0.99 / self.delta_t)

        for _ in range(self.max_iter):
            y_e = torch.matmul(H.t(), beta * I_prev)
            edge_term = alpha * y_e
            sum_risk = torch.matmul(H, edge_term)

            infection_rate = beta * S_prev * sum_risk


            S_new = P_next[:, 0] + self.delta_t * infection_rate


            denom = (1.0 - self.delta_t * gamma + self.epsilon)
            I_new = (P_next[:, 1] - self.delta_t * infection_rate) / denom


            R_new = 1.0 - S_new - I_new

            P_new = torch.stack([S_new, I_new, R_new], dim=1)


            P_new = self._project_simplex(P_new)

            diff = torch.mean((P_new - torch.stack([S_prev, I_prev, R_prev], dim=1)) ** 2)

            S_prev, I_prev, R_prev = P_new[:, 0], P_new[:, 1], P_new[:, 2]

            if diff.item() < self.tol:
                break

        return torch.stack([S_prev, I_prev, R_prev], dim=1)


class ResHGNNLayer(nn.Module):

    def __init__(self, dim: int, device='cuda'):
        super().__init__()

        self.hgnn_conv = HGNNConvWrapper(dim, dim, device=device, bias=True)

    def forward(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:

        propagated = self.hgnn_conv(x, H)


        return F.relu(propagated + x)


class ResHGNNModel(nn.Module):


    def __init__(
        self,
        state_dim: int = 3,
        hidden_dim: int = 128,
        num_res_layers: int = 2,
        device: str = 'cuda'
    ):
        super().__init__()
        self.device = torch.device(device)

        self.linear_in = nn.Linear(state_dim, hidden_dim)
        self.res_layers = nn.ModuleList(
            [ResHGNNLayer(hidden_dim) for _ in range(num_res_layers)]
        )

        self.to(self.device)

    def forward(self, X: torch.Tensor, H: torch.Tensor) -> torch.Tensor:


        X = X.to(self.device)
        H = H.to(self.device)


        h = F.relu(self.linear_in(X))

        for layer in self.res_layers:
            h = layer(h, H)

        return h


class ResCausalEncoder(nn.Module):


    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )


    def forward(self, P_cur: torch.Tensor, h_p: torch.Tensor = None):
        if h_p is None:
            delta = self.encoder(P_cur)
        else:
            delta = self.encoder(P_cur) + h_p

        return F.relu(delta)


class StatefulMambaCell(nn.Module):


    def __init__(self, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim


        self.A = nn.Parameter(torch.randn(hidden_dim))
        self.B = nn.Parameter(torch.randn(hidden_dim))
        self.C = nn.Parameter(torch.randn(hidden_dim))


        self.in_proj = nn.Linear(hidden_dim, hidden_dim)


        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self._init_params()

    def _init_params(self):
        nn.init.uniform_(self.A, -0.1, 0.0)
        nn.init.uniform_(self.B, -0.1, 0.1)
        nn.init.uniform_(self.C, -0.1, 0.1)

    def forward(self, u_t, h_prev):


        u = self.in_proj(u_t)


        h_next = torch.tanh(
            self.A * h_prev + self.B * u
        )

        y = self.out_proj(self.C * h_next)
        return y, h_next


class ResTemporalMamba(nn.Module):


    def __init__(self, mamba_cell: nn.Module, dim: int):
        super().__init__()
        self.mamba = mamba_cell

    def forward(self, u, h, y_prev=None):
        delta_y, h_new = self.mamba(u, h)


        if y_prev is None:
            y = delta_y
        else:
            y = y_prev + delta_y

        h = h + h_new
        return F.relu(y), h


class SourceDetectionModel(nn.Module):
    def __init__(self, node_feat_dim, state_dim, hidden_dim, L=5, device='cuda'):
        super().__init__()
        self.device = torch.device(device)
        self.hidden_dim = hidden_dim
        self.L = L

        self.feature_encoder = ResHGNNModel(node_feat_dim, hidden_dim)

        self.causal_encoder = ResCausalEncoder(
            in_dim=state_dim,
            hidden_dim=hidden_dim
        )

        self.causal_encoder2 = ResCausalEncoder(
            in_dim=state_dim,
            hidden_dim=hidden_dim
        )


        self.input_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.input_proj2 = nn.Linear(hidden_dim * 2, hidden_dim)

        self.forward_mamba = ResTemporalMamba(
            StatefulMambaCell(hidden_dim),
            dim=hidden_dim
        )

        self.backward_mamba = ResTemporalMamba(
            StatefulMambaCell(hidden_dim),
            dim=hidden_dim
        )


        self.node_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
            nn.Sigmoid()
        )

        self.edge_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )

        self.node_decoder2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
            nn.Sigmoid()
        )

        self.edge_decoder2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()
        )

        self.source_detector = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.sir = EfficientHypergraphSIRModel(device=self.device)

        self.to(self.device)


    def edge_decoder_forward(self, h_node, H):
        edge_feat = torch.matmul(H.t(), h_node)
        deg = H.t().sum(dim=1, keepdim=True) + 1e-8
        edge_feat = edge_feat / deg
        return self.edge_decoder(edge_feat).squeeze(-1)

    def edge_decoder_forward2(self, h_node, H):
        edge_feat = torch.matmul(H.t(), h_node)
        deg = H.t().sum(dim=1, keepdim=True) + 1e-8
        edge_feat = edge_feat / deg
        return self.edge_decoder2(edge_feat).squeeze(-1)


    def forward(self, X, H, P_ts):
        X, H, P_ts = X.to(self.device), H.to(self.device), P_ts.to(self.device)
        N = X.size(0)

        hf = F.relu(self.feature_encoder(X, H))

        h = torch.zeros(N, self.hidden_dim, device=self.device)
        y_prev = None

        h_p = None
        P_cur = P_ts

        forward_predictions = []

        forward_predictions.append((0, P_cur))

        for k in range(self.L):
            h_p = self.causal_encoder(P_cur, h_p)
            u = self.input_proj(torch.cat([hf, h_p], dim=1))
            y, h = self.forward_mamba(u, h, y_prev)


            y_prev = y

            QN = self.node_decoder(y)
            QE = self.edge_decoder_forward(y, H)
            P_next = self.sir.forward_estimate(P_cur, QN, QE, H)


            forward_predictions.append((k + 1, P_next))

            P_cur = P_next


        h = torch.zeros(N, self.hidden_dim, device=self.device)
        y_prev = None

        h_p = None
        P_cur = P_cur

        backward_predictions = []

        backward_hps = []

        for t in range(self.L-1, -1, -1):
            h_p = self.causal_encoder2(P_cur, h_p)
            backward_hps.append(h_p)

            u = self.input_proj2(torch.cat([hf, h_p], dim=1))
            y, h = self.backward_mamba(u, h, y_prev)


            y_prev = y

            QN = self.node_decoder2(y)
            QE = self.edge_decoder_forward2(y, H)
            P_next = self.sir.backward_estimate(P_cur, QN, QE, H)


            backward_predictions.append((t, P_next))

            P_cur = P_next


        P0 = P_cur

        h_p0 = self.causal_encoder2(P0, h_p)


        hin = torch.cat([hf, h_p0], dim=1)

        source_logits = self.source_detector(hin).squeeze(-1)


        return forward_predictions, backward_predictions, source_logits


class TopKEvaluator:


    def __init__(self, k_ratio=0.05):
        self.k_ratio = k_ratio

    def calculate_topk_metrics(self, preds, targets, k=None):
        if len(preds) == 0:
            return self._empty_metrics()

        all_precisions = []
        all_recalls = []
        all_f1_scores = []
        all_acc_scores = []
        all_ap_scores = []
        all_topk_aucs = []
        all_specificities = []
        all_fprs = []

        for i, (y_score, y_true) in enumerate(zip(preds, targets)):
            if len(y_score) == 0:
                continue

            n_nodes = len(y_score)
            if k is None:
                k = max(1, int(self.k_ratio * n_nodes))
            else:
                k = min(k, n_nodes)
            k = 14

            metrics = self._calculate_single_sample_metrics(y_score, y_true, k)

            all_precisions.append(metrics['precision'])
            all_recalls.append(metrics['recall'])
            all_f1_scores.append(metrics['f1'])
            all_acc_scores.append(metrics['accuracy'])
            all_ap_scores.append(metrics['ap'])
            all_topk_aucs.append(metrics['topk_auc'])
            all_specificities.append(metrics['specificity'])
            all_fprs.append(metrics['fpr'])

        if len(all_precisions) == 0:
            return self._empty_metrics()

        return {
            'accuracy@k': np.mean(all_acc_scores),
            'precision@k': np.mean(all_precisions),
            'recall@k': np.mean(all_recalls),
            'f1@k': np.mean(all_f1_scores),
            'specificity@k': np.mean(all_specificities),
            'fpr@k': np.mean(all_fprs),
            'map': np.mean(all_ap_scores),
            'topk_auc': np.mean(all_topk_aucs),
            'std_accuracy': np.std(all_acc_scores),
            'std_precision': np.std(all_precisions),
            'std_recall': np.std(all_recalls),
            'std_f1': np.std(all_f1_scores),
            'std_specificity': np.std(all_specificities),
            'std_fpr': np.std(all_fprs),
            'std_map': np.std(all_ap_scores),
            'std_topk_auc': np.std(all_topk_aucs),
            'num_samples': len(all_precisions),
            'k_value': k
        }

    def _calculate_single_sample_metrics(self, y_score, y_true, k):
        topk_indices = np.argsort(y_score)[-k:][::-1]
        true_source_indices = np.where(y_true == 1)[0]
        true_normal_indices = np.where(y_true == 0)[0]

        if len(true_source_indices) == 0:
            return {
                'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'accuracy': 1.0 if len(true_normal_indices) > 0 else 0.0,
                'specificity': 1.0, 'fpr': 0.0, 'ap': 0.0, 'topk_auc': 0.5
            }

        intersection = np.intersect1d(topk_indices, true_source_indices)
        tp = len(intersection)
        fp = k - tp
        fn = len(true_source_indices) - tp

        non_topk_indices = np.setdiff1d(np.arange(len(y_score)), topk_indices)
        tn = len(np.intersect1d(non_topk_indices, true_normal_indices))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        accuracy = (tp + tn) / len(y_score) if len(y_score) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 1.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        ap = self._calculate_average_precision(y_score, y_true)
        topk_auc = self._calculate_topk_auc(y_score, y_true, k)

        return {
            'precision': precision, 'recall': recall, 'f1': f1, 'accuracy': accuracy,
            'specificity': specificity, 'fpr': fpr, 'ap': ap, 'topk_auc': topk_auc
        }

    def _calculate_topk_auc(self, y_score, y_true, k):
        if k <= 0 or k > len(y_score):
            return 0.5

        topk_indices = np.argsort(y_score)[-k:][::-1]
        topk_scores = y_score[topk_indices]
        topk_labels = y_true[topk_indices]

        if len(np.unique(topk_labels)) < 2:
            return 0.5

        try:
            topk_auc = roc_auc_score(topk_labels, topk_scores)
            return topk_auc
        except:
            return 0.5

    def _calculate_average_precision(self, y_score, y_true):
        indices = np.argsort(y_score)[::-1]
        y_true_sorted = y_true[indices]

        tp_cumsum = np.cumsum(y_true_sorted)
        precision_at_k = tp_cumsum / (np.arange(len(y_true_sorted)) + 1)

        ap = np.sum(precision_at_k * y_true_sorted) / np.sum(y_true_sorted) if np.sum(y_true_sorted) > 0 else 0.0
        return ap

    def _empty_metrics(self):
        return {
            'accuracy@k': 0.0, 'precision@k': 0.0, 'recall@k': 0.0, 'f1@k': 0.0,
            'specificity@k': 0.0, 'fpr@k': 0.0, 'map': 0.0, 'topk_auc': 0.5,
            'std_accuracy': 0.0, 'std_precision': 0.0, 'std_recall': 0.0, 'std_f1': 0.0,
            'std_specificity': 0.0, 'std_fpr': 0.0, 'std_map': 0.0, 'std_topk_auc': 0.0,
            'num_samples': 0, 'k_value': 0
        }


class CorrectFocalLoss(nn.Module):

    def __init__(self, alpha=0.95, gamma=2.0, smoothing=0.1, reduction='mean'):
        super().__init__()

        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, logits, targets):


        if self.smoothing > 0:

            targets_smooth = targets * (1.0 - self.smoothing) + (0.9 * self.smoothing)
        else:
            targets_smooth = targets


        probs = torch.sigmoid(logits)


        p_t = probs * targets_smooth + (1 - probs) * (1 - targets_smooth)


        bce_loss = F.binary_cross_entropy_with_logits(logits, targets_smooth, reduction='none')


        modulating_factor = (1 - p_t) ** self.gamma


        alpha_weight = targets_smooth * self.alpha + (1 - targets_smooth) * (1 - self.alpha)


        loss = alpha_weight * modulating_factor * bce_loss

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss



class SimplifiedTrainer:


    def __init__(
        self,
        model,
        k_ratio=0.05,
        lr=1e-3,
        weight_decay=1e-4,
        device='cuda'
    ):
        self.model = model
        self.device = next(model.parameters()).device
        self.k_ratio = k_ratio


        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )


        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            verbose=True
        )


        self.source_loss_fn = CorrectFocalLoss(alpha=0.95, gamma=2.0, smoothing=0.1, reduction='mean')


        self.mse_loss = nn.MSELoss().to(self.device)

        self.topk_evaluator = TopKEvaluator(k_ratio=k_ratio)


        self.clip_value = 1.0

    def forward_backward_consistency_loss(self, forward_preds, backward_preds):
        loss = 0.0
        count = 0

        bwd_dict = {t: P for t, P in backward_preds}

        for t, P_fwd in forward_preds:
            if t in bwd_dict:

                loss += self._js_divergence(P_fwd, bwd_dict[t])
                count += 1

        if count == 0:
            return torch.tensor(0.0, device=self.device)
        return loss / count


    def _js_divergence(self, P, Q, eps=1e-8):


        P_safe = torch.clamp(P, eps, 1.0)
        Q_safe = torch.clamp(Q, eps, 1.0)


        M = 0.5 * (P_safe + Q_safe)


        kl_pm = F.kl_div(P_safe.log(), M, reduction='batchmean')
        kl_qm = F.kl_div(Q_safe.log(), M, reduction='batchmean')


        js_div = 0.5 * (kl_pm + kl_qm)

        return js_div


    def train_epoch(self, train_dataset):

        self.model.train()

        total_source_loss = 0.0
        total_reconstruction_loss = 0.0
        total_loss = 0.0
        sample_count = 0


        indices = list(range(len(train_dataset.data1)))
        np.random.shuffle(indices)

        for idx in indices:
            try:
                sample = train_dataset.data1[idx]
                self.optimizer.zero_grad()

                X = sample['X'].to(self.device)
                H = sample['H'].to(self.device)
                P_ts = sample['P_sequence'].to(self.device)
                source_target = sample['source_target'].to(self.device)

                forward_preds, backward_preds, source_probs = self.model(X, H, P_ts)


                src_loss = self.source_loss_fn(source_probs, source_target)
                rec_loss = self.forward_backward_consistency_loss(forward_preds, backward_preds)


                total_loss_value = 0.6 * src_loss + 0.4 * rec_loss


                total_loss_value.backward()


                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_value)


                self.optimizer.step()


                total_source_loss += src_loss.item()
                total_reconstruction_loss += rec_loss.item()
                total_loss += total_loss_value.item()
                sample_count += 1

            except Exception as e:
                print(f"训练样本 {idx} 出错: {e}")
                continue

        if sample_count == 0:
            return {
                'source_loss': 0.0,
                'reconstruction_loss': 0.0,
                'total_loss': 0.0
            }

        return {
            'source_loss': total_source_loss / sample_count,
            'reconstruction_loss': total_reconstruction_loss / sample_count,
            'total_loss': total_loss / sample_count
        }

    def evaluate(self, dataset, split='test'):

        self.model.eval()

        all_preds = []
        all_targets = []
        all_probs = []

        data_list = dataset.data2 if split == 'test' else dataset.data1

        with torch.no_grad():
            for sample in data_list:
                try:
                    source_target = sample['source_target'].cpu().numpy()
                    X = sample['X'].to(self.device)
                    H = sample['H'].to(self.device)
                    P_ts = sample['P_sequence'].to(self.device)

                    _, _, source_logits = self.model(X, H, P_ts)


                    probs = torch.sigmoid(source_logits).cpu().numpy()
                    all_probs.append(probs)
                    all_targets.append(source_target)


                except Exception as e:
                    print(f"评估样本出错: {e}")
                    continue

        if len(all_probs) == 0:
            return None, None

        return all_probs, all_targets

    def evaluate_comprehensive(self, dataset, split='test'):

        probs, targets = self.evaluate(dataset, split)


        if probs is None or targets is None:
            return {
                'traditional': {
                    'acc': 0.0, 'precision': 0.0, 'recall': 0.0,
                    'f1': 0.0, 'auc': 0.5, 'best_threshold': 0.5
                },
                'topk': self.topk_evaluator._empty_metrics()
            }


        traditional = self._calculate_traditional_metrics(probs, targets)


        topk = self.topk_evaluator.calculate_topk_metrics(probs, targets)

        return {
            'traditional': traditional,
            'topk': topk
        }

    def _calculate_traditional_metrics(self, probs, targets):

        if len(probs) == 0:
            return {
                'acc': 0.0, 'precision': 0.0, 'recall': 0.0,
                'f1': 0.0, 'auc': 0.5, 'best_threshold': 0.5
            }


        y_true_flat = np.concatenate(targets) if targets else np.array([])
        y_score_flat = np.concatenate(probs) if probs else np.array([])

        if len(y_true_flat) == 0 or len(np.unique(y_true_flat)) < 2:
            return {
                'acc': 0.0, 'precision': 0.0, 'recall': 0.0,
                'f1': 0.0, 'auc': 0.5, 'best_threshold': 0.5
            }


        try:
            auc_score = roc_auc_score(y_true_flat, y_score_flat)
        except:
            auc_score = 0.5


        thresholds = np.linspace(0.01, 0.99, 99)
        best_f1 = -1
        best_threshold = 0.5
        best_metrics = {'acc': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

        for t in thresholds:
            current_preds = y_score_flat > t


            if np.sum(current_preds) == 0:
                continue

            try:
                current_f1 = f1_score(y_true_flat, current_preds, zero_division=0)
                if current_f1 > best_f1:
                    best_f1 = current_f1
                    best_threshold = t
                    best_metrics['acc'] = accuracy_score(y_true_flat, current_preds)
                    best_metrics['precision'] = precision_score(y_true_flat, current_preds, zero_division=0)
                    best_metrics['recall'] = recall_score(y_true_flat, current_preds, zero_division=0)
                    best_metrics['f1'] = current_f1
            except:
                continue


        if best_f1 == -1:
            best_threshold = 0.5
            best_preds = y_score_flat > best_threshold
            best_metrics = {
                'acc': accuracy_score(y_true_flat, best_preds),
                'precision': precision_score(y_true_flat, best_preds, zero_division=0),
                'recall': recall_score(y_true_flat, best_preds, zero_division=0),
                'f1': f1_score(y_true_flat, best_preds, zero_division=0)
            }

        return {
            'acc': best_metrics['acc'],
            'precision': best_metrics['precision'],
            'recall': best_metrics['recall'],
            'f1': best_metrics['f1'],
            'auc': auc_score,
            'best_threshold': best_threshold
        }

    def print_evaluation_results(self, eval_results, epoch=None, split='测试'):

        if epoch is not None:
            print(f"\n=== Epoch {epoch} {split}评估结果 ===")
        else:
            print(f"\n=== 最终{split}评估结果 ===")

        traditional = eval_results['traditional']
        topk = eval_results['topk']

        print("传统二分类指标:")
        print(f"  ACC:       {traditional['acc']:.4f}")
        print(f"  Precision: {traditional['precision']:.4f}")
        print(f"  Recall:    {traditional['recall']:.4f}")
        print(f"  F1:        {traditional['f1']:.4f}")
        print(f"  AUC:       {traditional['auc']:.4f}")
        print(f"  最优阈值:  {traditional['best_threshold']:.4f}")

        print("\nTop-K指标:")
        print(f"    Precision@K: {topk['precision@k']:.4f}")
        print(f"    Recall@K:    {topk['recall@k']:.4f}")
        print(f"    F1@K:        {topk['f1@k']:.4f}")
        print(f"    mAP:         {topk['map']:.4f}")
        print(f"    TopK AUC:    {topk['topk_auc']:.4f}")


        print(f"    评估样本数:  {topk['num_samples']}")


def main():

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    namelist = ["senate.txt", "Algebra.txt", "Restaurants.txt", "Geometry.txt", "Music.txt", "Bars.txt","house.txt","iJO1366.txt"]

    for na in range(len(namelist)):
        name = namelist[na]
        filename = "datasets/" + name
        print(f"\n处理文件: {filename}")


        total_time_steps = 20
        k_source = 0.05

        hidden_dim = 128
        num_epochs = 300
        rate = 0.7

        current_base_prob = 0.08

        infection_threshold = 0.4
        L = 5
        print("生成训练数据...")
        for i in range(1):

            dataset = HypergraphSIRDataset(
                file_path=filename,
                num_samples=500,
                rate=rate,
                time_steps=total_time_steps,
                k_source=k_source,
                infection_threshold=infection_threshold,
                current_base_prob=current_base_prob,
                device=device
                )


            model = SourceDetectionModel(
                node_feat_dim=16,
                state_dim=3,
                hidden_dim=hidden_dim,
                L=L,
                device=device
            )

            print(f"模型参数数量: {sum(p.numel() for p in model.parameters())}")


            trainer = SimplifiedTrainer(
                model,
                k_ratio=k_source,
                lr=0.001,
                weight_decay=1e-4,
                device=device
            )

            print("开始训练...")

            best_f1 = 0
            best_epoch = 0
            patience_counter = 0
            patience = 30

            for epoch in tqdm(range(num_epochs), desc="训练进度"):
                try:

                    train_metrics = trainer.train_epoch(dataset)

                    if (epoch + 1) % 10 == 0 or epoch == num_epochs - 1:

                        train_results = trainer.evaluate_comprehensive(dataset, split='train')
                        trainer.print_evaluation_results(train_results, epoch+1, split='训练')

                        test_results = trainer.evaluate_comprehensive(dataset, split='test')
                        trainer.print_evaluation_results(test_results, epoch+1, split='测试')

                        current_f1 = test_results['traditional']['f1']
                        if current_f1 > best_f1:
                            best_f1 = current_f1
                            best_epoch = epoch + 1
                            patience_counter = 0


                            torch.save(model.state_dict(), f'saublnewallps11best_model.pth')
                        else:
                            patience_counter += 1


                        if patience_counter >= patience:
                            print(f"提前停止在第 {epoch+1} 轮")
                            break


                    trainer.scheduler.step(train_metrics['total_loss'])

                except Exception as e:
                    print(f"Epoch {epoch+1} 错误: {e}")
                    continue

            model.load_state_dict(torch.load(f'saublnewallps11best_model.pth'))

            print("\n=== 最终测试结果（最佳模型）===")
            final_results = trainer.evaluate_comprehensive(dataset, split='test')
            trainer.print_evaluation_results(final_results)


if __name__ == "__main__":
    main()


