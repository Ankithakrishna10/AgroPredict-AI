
import torch
import torch.nn as nn
import torch.nn.functional as F


class ANFIS(nn.Module):

    def __init__(self, input_dim, num_rules=32):
        super(ANFIS, self).__init__()

        self.input_dim = input_dim
        self.num_rules = num_rules

        # Layer 1: Trainable Gaussian membership parameters
        self.centers = nn.Parameter(
            torch.randn(num_rules, input_dim) * 0.5
        )

        self.raw_widths = nn.Parameter(
            torch.ones(num_rules, input_dim)
        )

        # Layer 4: Sugeno consequent parameters
        self.weights = nn.Parameter(
            torch.randn(num_rules, input_dim) * 0.01
        )

        self.bias = nn.Parameter(
            torch.zeros(num_rules)
        )

    def membership(self, x):

        widths = F.softplus(self.raw_widths) + 1e-4

        x = x.unsqueeze(1)

        distance = (x - self.centers) / widths

        log_membership = -0.5 * distance.pow(2)

        return log_membership

    def rule_strengths(self, x):

        # Layer 1: Gaussian membership
        log_membership = self.membership(x)

        # Layer 2: Product of membership values
        # Calculated in log space for numerical stability
        log_firing = log_membership.sum(dim=2)

        # Layer 3: Normalize rule strengths
        normalized = torch.softmax(log_firing, dim=1)

        return normalized

    def forward(self, x):

        # Normalized fuzzy rule strengths
        normalized = self.rule_strengths(x)

        # Layer 4: Linear consequent outputs
        consequent = x @ self.weights.T + self.bias

        # Layer 5: Weighted sum
        output = torch.sum(
            normalized * consequent,
            dim=1
        )

        return output


# Test model architecture
if __name__ == "__main__":

    from pathlib import Path
    import numpy as np

    BASE_DIR = Path(__file__).resolve().parent.parent

    data = np.load(
        BASE_DIR / "models" / "processed_data.npz"
    )

    input_dim = data["X_train"].shape[1]

    model = ANFIS(
        input_dim=input_dim,
        num_rules=32
    )

    sample = torch.tensor(
        data["X_train"][:5],
        dtype=torch.float32
    )

    with torch.no_grad():

        output = model(sample)
        rules = model.rule_strengths(sample)

    print("===== ANFIS MODEL ARCHITECTURE =====")

    print(model)

    print("\nInput Features:", input_dim)
    print("Number of Fuzzy Rules:", model.num_rules)

    print(
        "Trainable Parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("Input Shape:", sample.shape)
    print("Output Shape:", output.shape)
    print("Rule Strength Shape:", rules.shape)

    print("\nANFIS Model Created Successfully!")
