import onnx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from onnx import numpy_helper
import torchvision.transforms as transforms

class ONNXReader:
    def __init__(self, onnx_file="none"):
        """
        Initialise l'extracteur de paramètres ONNX.
        """
        self.onnx_file = onnx_file
        self.layers_info = [] 
        self.input_shape = None
        self.output_size = 0

    def onnx2nnet(self, onnx_file):
        """
        Extrait les paramètres du modèle ONNX en suivant l'ordre exact des opérations.
        """
        model = onnx.load(onnx_file)
        graph = model.graph
        
        # Get input info
        initializer_names = set(init.name for init in graph.initializer)
        real_inputs = [inp for inp in graph.input if inp.name not in initializer_names]
        assert len(real_inputs) == 1, f"Expected 1 input, got {len(real_inputs)}"
        input_name = real_inputs[0].name
        
        # Get output info
        assert len(graph.output) == 1, f"Expected 1 output, got {len(graph.output)}"
        output_name = graph.output[0].name
        
        # Get input shape
        for inp in graph.input:
            if inp.name == input_name:
                dims = [dim.dim_value for dim in inp.type.tensor_type.shape.dim]
                if len(dims) == 4:
                    self.input_shape = tuple(dims[1:]) 
                break
        
        # Create initializer dictionary
        initializers = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
        
        # Build a graph to trace connections
        node_outputs = {}
        for node in graph.node:
            for output in node.output:
                node_outputs[output] = node
        
        # Trace from input to output
        def trace_path(current_name, visited=None):
            if visited is None:
                visited = set()
            
            if current_name in visited or current_name == output_name:
                return []
            
            visited.add(current_name)
            
            if current_name not in node_outputs:
                return []
            
            node = node_outputs[current_name]
            path = [node]
            
            # Find next node
            for next_name in node.output:
                path.extend(trace_path(next_name, visited))
            
            return path
        
        # Process nodes in order
        current_tensor = input_name
        pending_bn = None  # Store BN params waiting for Conv
        
        for node in graph.node:
            if current_tensor not in node.input:
                continue
                
            if node.op_type == "Conv":
                weight_name = node.input[1]
                bias_name = node.input[2] if len(node.input) > 2 else None
                
                weights = initializers[weight_name]
                biases = initializers[bias_name] if bias_name else np.zeros(weights.shape[0])
                
                attrs = {attr.name: attr for attr in node.attribute}
                kernel_size = tuple(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else (3, 3)
                stride = tuple(attrs["strides"].ints) if "strides" in attrs else (1, 1)
                padding = tuple(attrs["pads"].ints[:2]) if "pads" in attrs else (0, 0)
                
                layer_info = {
                    'type': 'Conv2d',
                    'weight': weights,
                    'bias': biases,
                    'kernel_size': kernel_size,
                    'stride': stride,
                    'padding': padding
                }
                
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type == "BatchNormalization":
                scale = initializers[node.input[1]]
                bias = initializers[node.input[2]]
                mean = initializers[node.input[3]]
                var = initializers[node.input[4]]
                
                epsilon = 1e-5
                for attr in node.attribute:
                    if attr.name == "epsilon":
                        epsilon = attr.f
                
                layer_info = {
                    'type': 'BatchNorm2d',
                    'weight': scale,
                    'bias': bias,
                    'running_mean': mean,
                    'running_var': var,
                    'eps': epsilon
                }
                
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type == "Relu":
                layer_info = {'type': 'ReLU'}
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type == "MaxPool":
                attrs = {attr.name: attr for attr in node.attribute}
                kernel_size = tuple(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else (2, 2)
                stride = tuple(attrs["strides"].ints) if "strides" in attrs else (2, 2)
                padding = tuple(attrs["pads"].ints[:2]) if "pads" in attrs else (0, 0)
                
                layer_info = {
                    'type': 'MaxPool2d',
                    'kernel_size': kernel_size,
                    'stride': stride,
                    'padding': padding
                }
                
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type in ["AveragePool", "GlobalAveragePool"]:
                attrs = {attr.name: attr for attr in node.attribute}
                kernel_size = tuple(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else (1, 1)
                stride = tuple(attrs["strides"].ints) if "strides" in attrs else (1, 1)
                padding = tuple(attrs["pads"].ints[:2]) if "pads" in attrs else (0, 0)
                
                layer_info = {
                    'type': 'AvgPool2d',
                    'kernel_size': kernel_size,
                    'stride': stride,
                    'padding': padding
                }
                
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type == "Flatten":
                layer_info = {'type': 'Flatten'}
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type == "Reshape":
                # Treated as Flatten
                layer_info = {'type': 'Flatten'}
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type == "Gemm":
                weight_name = node.input[1]
                bias_name = node.input[2]
                
                weights = initializers[weight_name]
                biases = initializers[bias_name]
                
                layer_info = {
                    'type': 'Linear',
                    'weight': weights,
                    'bias': biases
                }
                
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type == "MatMul":
                weight_name = node.input[1] if node.input[0] == current_tensor else node.input[0]
                weights = initializers[weight_name]
                
                layer_info = {
                    'type': 'Linear',
                    'weight': weights,
                    'bias': None  # Will be added by next Add node
                }
                
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type == "Add":
                # Check if this is adding bias to previous Linear layer
                if self.layers_info and self.layers_info[-1]['type'] == 'Linear' and self.layers_info[-1]['bias'] is None:
                    bias_name = node.input[1] if node.input[0] == current_tensor else node.input[0]
                    if bias_name in initializers:
                        self.layers_info[-1]['bias'] = initializers[bias_name]
                
                current_tensor = node.output[0]
                
            elif node.op_type == "Dropout":
                layer_info = {'type': 'Dropout'}
                self.layers_info.append(layer_info)
                current_tensor = node.output[0]
                
            elif node.op_type in ["Shape", "Constant", "Unsqueeze", "Concat", "Gather"]:
                # Skip shape manipulation ops
                if node.output:
                    current_tensor = node.output[0]
            else:
                print(f"Avertissement: Opération '{node.op_type}' ignorée")
        
        # Get output size from last Linear layer
        for layer in reversed(self.layers_info):
            if layer['type'] == 'Linear':
                self.output_size = layer['weight'].shape[0]
                break
        
        return self.layers_info

    def onnxToNN(self, activation_function="relu"):
        """
        Crée un modèle PyTorch à partir des informations extraites.
        
        Args:
            activation_function (str): Fonction d'activation à utiliser ("relu", "tanh", "sigmoid", "none")
        """
        return NNBuilder(self.layers_info, self.input_shape, self.output_size, activation_function)


class NNBuilder(nn.Module):
    def __init__(self, layers_info, input_shape, output_size, af="relu"):
        """
        Construit le modèle PyTorch à partir des informations de couches.
        
        Args:
            layers_info: Liste des informations de couches
            input_shape: Forme de l'entrée (C, H, W)
            output_size: Taille de la sortie
            af: Fonction d'activation ("relu", "tanh", "sigmoid", "none")
        """
        super(NNBuilder, self).__init__()
        
        self.af = af.lower()
        self.input_shape = input_shape
        self.output_size = output_size
        self.hiddens = []
        self.layers = nn.ModuleList()
        self.layer_types = []
        
        # Initialize lists to store weights and biases
        self.dense_weights = []
        self.dense_biases = []
        self.conv_weights = []
        self.conv_biases = []
        
        for layer_info in layers_info:
            layer_type = layer_info['type']
            self.layer_types.append(layer_type)
            
            if layer_type == 'Conv2d':
                in_ch = layer_info['weight'].shape[1]
                out_ch = layer_info['weight'].shape[0]
                layer = nn.Conv2d(
                    in_ch, out_ch,
                    kernel_size=layer_info['kernel_size'],
                    stride=layer_info['stride'],
                    padding=layer_info['padding']
                )
                layer.weight.data = torch.tensor(layer_info['weight'], dtype=torch.float32)
                layer.bias.data = torch.tensor(layer_info['bias'], dtype=torch.float32)
                self.layers.append(layer)
                # Store conv weights and biases
                self.conv_weights.append(layer.weight)
                self.conv_biases.append(layer.bias)
                
            elif layer_type == 'BatchNorm2d':
                num_features = layer_info['weight'].shape[0]
                layer = nn.BatchNorm2d(num_features, eps=layer_info['eps'])
                layer.weight.data = torch.tensor(layer_info['weight'], dtype=torch.float32)
                layer.bias.data = torch.tensor(layer_info['bias'], dtype=torch.float32)
                layer.running_mean.data = torch.tensor(layer_info['running_mean'], dtype=torch.float32)
                layer.running_var.data = torch.tensor(layer_info['running_var'], dtype=torch.float32)
                layer.eval()
                self.layers.append(layer)
                
            elif layer_type == 'ReLU':
                self.layers.append(nn.ReLU(inplace=False))
                
            elif layer_type == 'MaxPool2d':
                layer = nn.MaxPool2d(
                    kernel_size=layer_info['kernel_size'],
                    stride=layer_info['stride'],
                    padding=layer_info['padding']
                )
                self.layers.append(layer)
                
            elif layer_type == 'AvgPool2d':
                layer = nn.AvgPool2d(
                    kernel_size=layer_info['kernel_size'],
                    stride=layer_info['stride'],
                    padding=layer_info['padding']
                )
                self.layers.append(layer)
                
            elif layer_type == 'Flatten':
                self.layers.append(nn.Flatten())
                
            elif layer_type == 'Linear':
                in_features = layer_info['weight'].shape[1]
                out_features = layer_info['weight'].shape[0]
                layer = nn.Linear(in_features, out_features)
                layer.weight.data = torch.tensor(layer_info['weight'], dtype=torch.float32)
                if layer_info['bias'] is not None:
                    layer.bias.data = torch.tensor(layer_info['bias'], dtype=torch.float32)
                self.layers.append(layer)
                # Store dense weights and biases
                self.dense_weights.append(layer.weight[:-1])
                self.dense_biases.append(layer.bias[:-1])
                
            elif layer_type == 'Dropout':
                self.layers.append(nn.Dropout(0.5))
        
    
    def apply_activation(self, x, activation_function=None):
        """
        Applique la fonction d'activation.
        
        Args:
            x: Tensor d'entrée
            activation_function: Fonction d'activation à utiliser (override self.af si spécifié)
        """
        af = activation_function.lower() if activation_function else self.af
        
        if af == "relu":
            return F.relu(x)
        elif af == "tanh":
            return torch.tanh(x)
        elif af == "sigmoid":
            return torch.sigmoid(x)
        elif af == "none":
            return x
        else:
            raise ValueError(f"Fonction d'activation non supportée: {af}")
    
    def forward(self, x):
        """Forward pass à travers toutes les couches."""
        for layer in self.layers:
            x = layer(x)
        return x
    def feedforward(self, input_data, activation_function="none"):
        """
        Effectue une inférence sur les données d'entrée.
        
        Args:
            input_data: Données d'entrée (numpy array ou tensor)
            activation_function: Fonction d'activation ("relu", "tanh", "sigmoid", "none")
                                Si "none", utilise les activations déjà dans le modèle
                                Sinon, peut override les activations
        """
        self.hiddens = []
        use_custom_activation = activation_function.lower() != "none"
        active_function = activation_function.lower() if use_custom_activation else self.af
        
        # Convert to tensor if needed
        if isinstance(input_data, np.ndarray):
            input_tensor = torch.tensor(input_data, dtype=torch.float32)
        else:
            input_tensor = input_data
        
        # Adjust dimensions
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        elif input_tensor.ndim != 4:
            raise ValueError(f"Expected 4D input (B,C,H,W), got shape {input_tensor.shape}")
        
        # Validate input shape
        if input_tensor.shape[1:] != self.input_shape:
            raise ValueError(f"Input shape {input_tensor.shape[1:]} doesn't match expected {self.input_shape}")
        
        # Move to device
        device = next(self.parameters()).device
        x = input_tensor.to(device)
        
        # Count Linear layers to identify the last one
        linear_indices = [i for i, layer in enumerate(self.layers) if isinstance(layer, nn.Linear)]
        last_linear_idx = linear_indices[-1] if linear_indices else -1
        
        # Forward pass with hidden layer capture
        for i, layer in enumerate(self.layers):
            x = layer(x)
            
            # Capture output of Linear layers (except the last one)
            if isinstance(layer, nn.Linear) and i != last_linear_idx:
                self.hiddens.append(x.cpu().detach().numpy())
        
        return x.cpu().detach().numpy()
