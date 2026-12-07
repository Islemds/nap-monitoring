import onnx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from onnx import numpy_helper
import torchvision.transforms as transforms
from read_data import image_processing


class ONNXReader:
    def __init__(self, onnx_file="none"):
        """
        Initialise l'extracteur de paramètres ONNX.
        
        Args:
            onnx_file (str): Chemin vers le fichier ONNX.
        """
        self.onnx_file = onnx_file
        self.conv_weights = []  
        self.conv_biases = []   
        self.dense_weights = [] 
        self.dense_biases = []  
        self.output_weight = None  
        self.output_bias = None   
        self.conv_attributes = [] 
        self.pool_attributes = [] 
        self.input_size = None   
        self.output_size = 0    
        self.input_shape = None   # input shape (channels, height, width)

    def onnx2nnet(self, onnx_file):
        """
        Extrait les paramètres du modèle ONNX (poids, biais, attributs).
        
        Args:
            onnx_file (str): model path.
        
        Returns:
            tuple: weights.
        """
        model = onnx.load(onnx_file)
        graph = model.graph

        # inpt name
        initializer_names = set(init.name for init in graph.initializer)
        real_inputs = [inp for inp in graph.input if inp.name not in initializer_names]
        assert len(real_inputs) == 1, f"{len(real_inputs)}"
        input_name = real_inputs[0].name

        # not output name:
        assert len(graph.output) == 1, f"{len(graph.output)}"
        output_name = graph.output[0].name

        # get the input shape
        for inp in graph.input:
            if inp.name == input_name:
                dims = [dim.dim_value for dim in inp.type.tensor_type.shape.dim]
                if len(dims) == 4:
                    self.input_shape = tuple(dims[1:])  # (channels, height, width)
                    self.input_size = dims[1] * dims[2] * dims[3]
                break

        conv_weights = []
        conv_biases = []
        dense_weights = []
        dense_biases = []
        conv_attributes = []
        pool_attributes = []
        prev_matmul_output = None
        expecting_bias = False
        current_input = input_name

        for node in graph.node:
            if current_input not in node.input:
                continue

            if node.op_type == "Conv":
                weight_name = node.input[1]
                bias_name = node.input[2] if len(node.input) > 2 else None
                weights = numpy_helper.to_array(next(init for init in graph.initializer if init.name == weight_name))
                conv_weights.append(weights)
                if bias_name:
                    biases = numpy_helper.to_array(next(init for init in graph.initializer if init.name == bias_name))
                    conv_biases.append(biases)
                else:
                    conv_biases.append(np.zeros(weights.shape[0]))
                attrs = dict((attr.name, attr) for attr in node.attribute)
                conv_attrs = {
                    "kernel_size": tuple(attrs.get("kernel_shape").ints) if attrs.get("kernel_shape") else (1, 1),
                    "strides": tuple(attrs.get("strides").ints) if attrs.get("strides") else (1, 1),
                    "pads": tuple(attrs.get("pads").ints) if attrs.get("pads") else (0, 0, 0, 0)
                }
                conv_attributes.append(conv_attrs)
                current_input = node.output[0]
                expecting_bias = False

            elif node.op_type == "MaxPool":
                attrs = dict((attr.name, attr) for attr in node.attribute)
                pool_attrs = {
                    "kernel_size": tuple(attrs.get("kernel_shape").ints) if attrs.get("kernel_shape") else (1, 1),
                    "strides": tuple(attrs.get("strides").ints) if attrs.get("strides") else (1, 1),
                    "pads": tuple(attrs.get("pads").ints) if attrs.get("pads") else (0, 0, 0, 0)
                }
                pool_attributes.append(pool_attrs)
                current_input = node.output[0]
                expecting_bias = False

            elif node.op_type in ["Gemm", "MatMul"]:
                gemm = node.op_type == "Gemm"
                weight_name = node.input[1] if (gemm or node.input[0] == current_input) else node.input[0]
                weights = numpy_helper.to_array(next(init for init in graph.initializer if init.name == weight_name))

                if gemm:
                    assert len(node.input) == 3
                    bias_name = node.input[2]
                    biases = numpy_helper.to_array(next(init for init in graph.initializer if init.name == bias_name))
                    current_input = node.output[0]
                    expecting_bias = False
                else:
                    assert len(node.input) == 2
                    prev_matmul_output = node.output[0]
                    current_input = prev_matmul_output
                    expecting_bias = True
                    biases = None

                if current_input == output_name:
                    self.output_weight = weights
                    self.output_bias = biases if biases is not None else np.zeros(weights.shape[0])
                else:
                    dense_weights.append(weights)
                    if biases is not None:
                        dense_biases.append(biases)

            elif node.op_type == "Add" and expecting_bias and prev_matmul_output in node.input:
                bias_name = node.input[1] if node.input[0] == prev_matmul_output else node.input[0]
                biases = numpy_helper.to_array(next(init for init in graph.initializer if init.name == bias_name))
                if current_input == output_name:
                    self.output_bias = biases
                else:
                    dense_biases.append(biases)
                current_input = node.output[0]
                prev_matmul_output = None
                expecting_bias = False

            elif node.op_type in {"Relu", "Tanh", "Sigmoid", "Flatten", "Reshape", "Softmax", "LogSoftmax"}:
                current_input = node.output[0]
                expecting_bias = False
            elif node.op_type == "Sub":
                current_input = node.output[0]
                expecting_bias = False
            else:
                print(f"Opération non supportée: {node.op_type}")
                return None

        self.output_size = self.output_weight.shape[0] if self.output_weight is not None else 0
        self.conv_weights = conv_weights
        self.conv_biases = conv_biases
        self.dense_weights = dense_weights
        self.dense_biases = dense_biases
        self.conv_attributes = conv_attributes
        self.pool_attributes = pool_attributes

        if output_name == current_input and self.output_weight is not None:
            return (conv_weights, conv_biases, dense_weights, dense_biases, self.output_weight, self.output_bias, conv_attributes, pool_attributes)
        else:
            print("Échec de l'extraction des paramètres")
            print(f"output_name: {output_name}, current_input: {current_input}")
            print(f"conv_weights: {len(conv_weights)}, conv_biases: {len(conv_biases)}")
            print(f"dense_weights: {len(dense_weights)}, dense_biases: {len(dense_biases)}")
            print(f"output_weight: {self.output_weight is not None}, output_bias: {self.output_bias is not None}")
            return None

    def onnxToNN(self, activation_function="relu"):
        """
        Crée un modèle à partir des paramètres ONNX.
        
        """
        return NNBuilder(
            conv_weights=self.conv_weights,
            conv_biases=self.conv_biases,
            dense_weights=self.dense_weights,
            dense_biases=self.dense_biases,
            output_weight=self.output_weight,
            output_bias=self.output_bias,
            conv_attributes=self.conv_attributes,
            pool_attributes=self.pool_attributes,
            af=activation_function,
            input_size=self.input_size,
            output_size=self.output_size,
            input_shape=self.input_shape
        )

class NNBuilder(nn.Module):
    def __init__(self, conv_weights, conv_biases, dense_weights, dense_biases, output_weight, output_bias, conv_attributes, pool_attributes, af, input_size, output_size, input_shape):
        """
        Initialises a neural network model.
        """
        super(NNBuilder, self).__init__()
        
        self.af = af.lower()
        self.input_size = input_size
        self.output_size = output_size
        self.input_shape = input_shape
        self.hiddens = []
        # Store weights and biases for compatibility with get_h_size
        self.conv_weights = conv_weights
        self.conv_biases = conv_biases
        self.dense_weights = dense_weights
        self.dense_biases = dense_biases
        self.output_weight = output_weight
        self.output_bias = output_bias
        self.conv_attributes = conv_attributes
        self.pool_attributes = pool_attributes
        
        # conv layers
        self.conv_layers = nn.ModuleList() # Construction des couches convolutionnelles
        for weights, biases, attrs in zip(conv_weights, conv_biases, conv_attributes):
            conv_layer = nn.Conv2d(
                in_channels=weights.shape[1],
                out_channels=weights.shape[0],
                kernel_size=attrs["kernel_size"],
                stride=attrs["strides"],
                padding=(attrs["pads"][0], attrs["pads"][1])
            )
            conv_layer.weight.data = torch.tensor(weights, dtype=torch.float32)
            conv_layer.bias.data = torch.tensor(biases, dtype=torch.float32)
            self.conv_layers.append(conv_layer)
        
        #  max pooling 
        self.pool_layers = nn.ModuleList()
        for attrs in pool_attributes:
            pool_layer = nn.MaxPool2d(
                kernel_size=attrs["kernel_size"],
                stride=attrs["strides"],
                padding=(attrs["pads"][0], attrs["pads"][1])
            )
            self.pool_layers.append(pool_layer)
        
        # get the size after flattening
        self.flattened_size = self.computeflattened_size()
        
        # dense layers
        self.dense_layers = nn.ModuleList()
        for weights, biases in zip(dense_weights, dense_biases):
            dense_layer = nn.Linear(weights.shape[1], weights.shape[0])
            dense_layer.weight.data = torch.tensor(weights, dtype=torch.float32)
            dense_layer.bias.data = torch.tensor(biases, dtype=torch.float32)
            self.dense_layers.append(dense_layer)
        
        # output layer
        self.output_layer = nn.Linear(output_weight.shape[1], output_weight.shape[0])
        self.output_layer.weight.data = torch.tensor(output_weight, dtype=torch.float32)
        self.output_layer.bias.data = torch.tensor(output_bias, dtype=torch.float32)

    def computeflattened_size(self):
        """
        compute the size after conv and pooling layers
        """
        dummy_input = torch.zeros(1, *self.input_shape)
        with torch.no_grad():
            for i, conv in enumerate(self.conv_layers):
                dummy_input = self.apply_activation(conv(dummy_input))
                if i < len(self.pool_layers):
                    dummy_input = self.pool_layers[i](dummy_input)
        return dummy_input.numel() // dummy_input.shape[0]

    def apply_activation(self, x):
        """
        Activation function
        """
        if self.af == "relu":
            return F.relu(x)
        elif self.af == "tanh":
            return torch.tanh(x)
        elif self.af == "sigmoid":
            return torch.sigmoid(x)
        elif self.af == "none":
            return x
        else:
            raise ValueError(f"Fonction d'activation non supportée: {self.af}")

    def flatten(self, x):
        """Flattens the tensor for dense layers."""
        return x.view(x.size(0), -1)

    def feedforward(self, input_data, activation_function="none"):
        self.hiddens = []  
        use_custom_activation = activation_function.lower() != "none"
        active_function = activation_function.lower() if use_custom_activation else self.af

        # Converting input to PyTorch tensor
        if isinstance(input_data, np.ndarray):
            input_tensor = torch.tensor(input_data, dtype=torch.float32)
        else:
            input_tensor = input_data

        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        elif input_tensor.ndim != 4:
            raise ValueError(f" forme attendu! (batch_size, channels, height, width), obtenu {input_tensor.shape}")

        if input_tensor.shape[1:] != self.input_shape:
            raise ValueError(f"Forme d'entrée {input_tensor.shape[1:]} ne correspond pas à {self.input_shape}")

        # move the input to the same device of our model
        input_tensor = input_tensor.to(next(self.parameters()).device)

        # conv et pooling layers
        x = input_tensor
        for i, conv in enumerate(self.conv_layers):
            x = self.apply_activation(conv(x))
            if i < len(self.pool_layers):
                x = self.pool_layers[i](x)

        x = self.flatten(x)

        for dense in self.dense_layers:
            x = self.apply_activation(dense(x))
            self.hiddens.append(x.cpu().detach().numpy())

        output = self.output_layer(x)

        return output.cpu().detach().numpy()
