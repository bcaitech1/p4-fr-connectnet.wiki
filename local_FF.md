```python
class Locality_aware_Feedforward(nn.Module):

    def __init__(self, filter_size=2048, hidden_dim=512, dropout=0.1):
    
        super(Locality_aware_Feedforward, self).__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(hidden_dim, filter_size, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(filter_size),
            nn.ReLU(True),
            nn.Conv2d(filter_size, filter_size, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(filter_size),
            nn.ReLU(True),
            nn.Conv2d(filter_size, hidden_dim, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(True),
        )

    def forward(self, input, size): # (B, HxW, C)
        b,c,h,w = size
        input = input.transpose(1,2).view(b,c,h,w)
        input = self.layers(input) # (B, hidden, h,w)
        input = input.view(b,c,h*w).transpose(1,2)
        return input
        
class TransformerEncoderLayer(nn.Module):
    def __init__(self, input_size, filter_size, head_num, dropout_rate=0.2):
        ...
        ...
        # self.feedforward_layer = Feedforward(
        #     filter_size=filter_size, hidden_dim=input_size
        # )
        self.feedforward_layer = Locality_aware_Feedforward(
            filter_size=filter_size, hidden_dim=input_size
        )
        self.feedforward_norm = nn.LayerNorm(normalized_shape=input_size)

    def forward(self, input, size): # input : (B, HxW, hidden_dim)
        ...
        ...
        out = self.feedforward_norm(ff + out)
        return out
        
class TransformerEncoderFor2DFeatures(nn.Module):
    ...
    ...
    ...
    def forward(self, input): # (b, c, h, w)

        out = self.shallow_cnn(input)  # [b, hidden_dim, h, w]
        out = self.positional_encoding(out)  # [b, hidden_dim, h, w]

        # flatten
        b, c, h, w = out.size()
        out = out.view(b, c, h * w).transpose(1, 2)  # [b, h x w, hidden_dim]

        for layer in self.attention_layers:
            out = layer(out, (b,c,h,w))
        return out
```