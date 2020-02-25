## spdg.net


**`spdg.net.Net(ngram, architecture=None, output_size=10, device='cpu')`** (also possible **`spdg.Net(...)`**)

Class implementation of SPDG-ready neural network extending torch's `torch.nn.Module`. 

#### Parameters:
- `ngram`: input n-gram, required for loss function and dual variable initialization
- `architecture`: if `None`, then: 
```
torch.nn.Sequential(
  torch.nn.Linear(28*28, 300),
  torch.nn.ReLU(),
  torch.nn.Linear(300, 100),
  torch.nn.ReLU(),
  torch.nn.Linear(100, output_size)
)
```
- `output_size`: output size of neural network. Not used if `architecture` is not `None`.
- `device`: device hosting neural net. Default 'cpu'.

#### Available methods:
- `net.forward(x)` : forwards given data through a model. For testing purposes.
    - x: batch_size x net_input_size (784) tensor
    - returns: batch_size x output_size tensor
   
- `net.forward_sequences(x)` : forwards given data in form of sequences through a model.
    - x: batch_size x sequence_length (ngram.n) x net_input_size (784) tensor
    - returns: batch_size x sequence_length (ngram.n) x output_size tensor

- `net.loss(output, target)`: evaluates nll loss for given input and expected output. For testing purposes.
    - output: batch_size x net_input_size (784) tensor
    - target: batch_size length tensor (vector) 
    - returns: nll loss (tensor value)

- `net.loss_primal(output)`: evaluates primal loss on given output.
    - output: batch_size x sequence_length x output_size tensor (usually one returned by method `net.forward_sequences(...)`
    - returns: primal loss (tensor value)

- `net.loss_dual(output=None, primal_loss=None)`: evaluates dual loss either on given output, or based on previously evaluated primal loss. If primal_loss is `None`, then it is evaluated on output (if provided).
    - output: batch_size x sequence_length x output_size tensor (usually one returned by method `net.forward_sequences(...)`
    - primal_loss: primal loss (tensor value)
    - returns: dual loss (tensor value)