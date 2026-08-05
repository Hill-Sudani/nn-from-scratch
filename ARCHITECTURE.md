# Architecture and Mathematical Derivation

## 1. What this project is proving

The purpose of this project is not to invent a new neural-network API. It is
to make the computations hidden by a deep-learning framework visible and
auditable.

The model performs multi-class classification on MNIST using only NumPy for
numerical operations. There is no computation graph, automatic
differentiation, optimizer object, layer module, or prebuilt loss function.
The code must therefore do four jobs explicitly:

1. Calculate each layer's activations in the forward direction.
2. Calculate categorical cross-entropy from the predicted class
   probabilities.
3. Apply the chain rule in the reverse direction to obtain all six parameter
   gradients.
4. Subtract a learning-rate-scaled gradient from every weight and bias.

Matplotlib is used after the numerical work to save plots. Python's standard
library downloads and decompresses the dataset. Neither participates in the
model or gradient computation.

## 2. The exact architecture

Each MNIST image has 28 rows and 28 columns. Flattening it produces
\(28 \times 28 = 784\) input features. Pixel values are converted from unsigned
integers in \([0,255]\) to `float32` values in \([0,1]\).

The model in `train.py` is fixed to:

```text
Input:            784 normalized pixels
Hidden layer 1:   128 units, ReLU activation
Hidden layer 2:    64 units, ReLU activation
Output layer:      10 logits, then softmax
```

For a mini-batch containing \(B\) images, the parameters and activations are:

| Symbol | Code name | Shape | Meaning |
| --- | --- | --- | --- |
| \(X\) | `X` | \((B,784)\) | Batch of flattened images |
| \(W^{[1]}\) | `W1` | \((784,128)\) | Input-to-hidden-1 weights |
| \(b^{[1]}\) | `b1` | \((1,128)\) | Hidden-1 biases |
| \(Z^{[1]}\) | `Z1` | \((B,128)\) | Hidden-1 pre-activations |
| \(A^{[1]}\) | `A1` | \((B,128)\) | Hidden-1 ReLU outputs |
| \(W^{[2]}\) | `W2` | \((128,64)\) | Hidden-1-to-hidden-2 weights |
| \(b^{[2]}\) | `b2` | \((1,64)\) | Hidden-2 biases |
| \(Z^{[2]}\) | `Z2` | \((B,64)\) | Hidden-2 pre-activations |
| \(A^{[2]}\) | `A2` | \((B,64)\) | Hidden-2 ReLU outputs |
| \(W^{[3]}\) | `W3` | \((64,10)\) | Hidden-2-to-output weights |
| \(b^{[3]}\) | `b3` | \((1,10)\) | Output biases |
| \(Z^{[3]}\) | `Z3` | \((B,10)\) | Class scores, or logits |
| \(P\) | `P` | \((B,10)\) | Softmax class probabilities |

NumPy broadcasts a bias with shape \((1,n)\) across all \(B\) rows. The model
has:

```text
W1: 784 * 128 = 100,352 parameters
b1:             128 parameters
W2: 128 * 64  =   8,192 parameters
b2:              64 parameters
W3: 64 * 10   =     640 parameters
b3:              10 parameters
                    ----------------
Total:         109,386 trainable parameters
```

## 3. Forward propagation, one operation at a time

### 3.1 First affine layer

The first layer computes:

\[
Z^{[1]} = XW^{[1]} + b^{[1]}.
\]

With actual shapes:

```text
X  (B, 784) @ W1 (784, 128) = matrix product (B, 128)
matrix product (B, 128) + b1 (1, 128) = Z1 (B, 128)
```

For one example \(i\) and one hidden unit \(j\):

\[
z^{[1]}_{ij}
=
\sum_{k=1}^{784} x_{ik}w^{[1]}_{kj} + b^{[1]}_j.
\]

Thus hidden unit \(j\) receives a learned weighted sum of all 784 pixels.

### 3.2 First ReLU

ReLU is applied element by element:

\[
A^{[1]} = \operatorname{ReLU}(Z^{[1]}),
\qquad
\operatorname{ReLU}(z)=\max(0,z).
\]

The shape remains \((B,128)\). Positive pre-activations pass through unchanged;
negative pre-activations become zero.

### 3.3 Second affine layer

\[
Z^{[2]} = A^{[1]}W^{[2]} + b^{[2]}.
\]

Actual shapes:

```text
A1 (B, 128) @ W2 (128, 64) = matrix product (B, 64)
matrix product (B, 64) + b2 (1, 64) = Z2 (B, 64)
```

This is where the model can combine the lower-level features found by the
first hidden layer. A second-layer unit does not inspect raw pixels directly;
it learns combinations of the 128 first-layer activations.

### 3.4 Second ReLU

\[
A^{[2]} = \operatorname{ReLU}(Z^{[2]}).
\]

The shape remains \((B,64)\).

### 3.5 Output affine layer

\[
Z^{[3]} = A^{[2]}W^{[3]} + b^{[3]}.
\]

Actual shapes:

```text
A2 (B, 64) @ W3 (64, 10) = matrix product (B, 10)
matrix product (B, 10) + b3 (1, 10) = Z3 (B, 10)
```

Each row of \(Z^{[3]}\) contains ten unrestricted real numbers. These are
**logits**, not probabilities. A large logit means the model favors that
class relative to the other classes; its absolute value alone has no
probabilistic interpretation.

### 3.6 Softmax output

For example \(i\) and class \(k\):

\[
p_{ik}
=
\frac{\exp(z^{[3]}_{ik})}
{\sum_{c=1}^{10}\exp(z^{[3]}_{ic})}.
\]

Softmax makes every value positive and makes each example's ten outputs sum
to one. The result \(P\) therefore has shape \((B,10)\), and row \(i\) is a
categorical probability distribution over digits 0 through 9.

The code first subtracts the largest logit in each row:

\[
\tilde z_{ik}=z_{ik}-\max_c z_{ic}.
\]

This does not change softmax because:

\[
\frac{e^{z_k-c}}{\sum_j e^{z_j-c}}
=
\frac{e^{-c}e^{z_k}}{e^{-c}\sum_j e^{z_j}}
=
\frac{e^{z_k}}{\sum_j e^{z_j}}.
\]

It does prevent overflow. The largest shifted logit is zero, so the largest
exponential is \(e^0=1\), rather than a possibly unrepresentable number such
as \(e^{10000}\).

### 3.7 Cross-entropy loss

Let \(y_i\) be the integer true class for example \(i\). Let \(Y\) be its
one-hot representation, where \(y_{ik}=1\) only for the correct class and is
zero otherwise.

The mean categorical cross-entropy is:

\[
\mathcal L
=
-\frac{1}{B}\sum_{i=1}^{B}\sum_{k=1}^{10}
y_{ik}\log p_{ik}
=
-\frac{1}{B}\sum_{i=1}^{B}\log p_{i,y_i}.
\]

Only the log-probability assigned to the correct class contributes for each
example. Confident and correct predictions have loss near zero. Confident and
wrong predictions have a large loss.

The implementation uses integer labels rather than allocating a full one-hot
matrix for the loss. It selects `P[np.arange(B), labels]` and averages the
negative logarithm. This is mathematically identical to the one-hot formula.

## 4. Backpropagation: complete derivation for this network

### 4.1 What backpropagation is doing

Backpropagation repeatedly applies the multivariable chain rule. At a node in
the computation, it receives an **upstream gradient** describing how the loss
changes with that node's output. It multiplies by the node's local derivative
to describe how the loss changes with that node's inputs.

The forward graph is:

```text
X -> affine 1 -> Z1 -> ReLU -> A1
  -> affine 2 -> Z2 -> ReLU -> A2
  -> affine 3 -> Z3 -> softmax -> P -> cross-entropy -> L
```

The backward pass follows the arrows in reverse. The code caches
`X, Z1, A1, Z2, A2, Z3, P` because those forward values appear in the
derivatives.

### 4.2 Deriving the softmax-cross-entropy gradient

Consider one example and omit its row subscript temporarily. Softmax is:

\[
p_j = \frac{e^{z_j}}{\sum_c e^{z_c}}.
\]

Its Jacobian has two cases:

\[
\frac{\partial p_j}{\partial z_k}
=
\begin{cases}
p_j(1-p_j), & j=k,\\
-p_jp_k, & j\ne k.
\end{cases}
\]

Equivalently:

\[
\frac{\partial p_j}{\partial z_k}
=p_j(\delta_{jk}-p_k),
\]

where \(\delta_{jk}\) is 1 when \(j=k\) and 0 otherwise.

For one-hot target \(y\), the single-example loss is:

\[
L=-\sum_j y_j\log p_j.
\]

Differentiate with respect to logit \(z_k\):

\[
\frac{\partial L}{\partial z_k}
=
-\sum_j y_j \frac{1}{p_j}
\frac{\partial p_j}{\partial z_k}.
\]

Substitute the softmax derivative:

\[
\frac{\partial L}{\partial z_k}
=
-\sum_j y_j(\delta_{jk}-p_k).
\]

Split the sum:

\[
\frac{\partial L}{\partial z_k}
=
-y_k + p_k\sum_j y_j.
\]

A one-hot target sums to one, so:

\[
\boxed{\frac{\partial L}{\partial z_k}=p_k-y_k.}
\]

For a mean loss over \(B\) examples:

\[
\boxed{
dZ^{[3]}
=
\frac{1}{B}(P-Y)
}
\qquad \text{with shape }(B,10).
\]

In code, `dZ3` begins as a copy of `P`. One is subtracted from the correct
class in each row, which constructs \(P-Y\) without allocating \(Y\). The
result is divided by \(B\) exactly once. All later matrix operations propagate
that averaging factor, so the other gradients must not divide by \(B\) again.

### 4.3 Output-layer parameter gradients

The output affine equation is:

\[
Z^{[3]}=A^{[2]}W^{[3]}+b^{[3]}.
\]

For an individual weight:

\[
z^{[3]}_{ik}
=
\sum_{j=1}^{64}a^{[2]}_{ij}w^{[3]}_{jk}+b^{[3]}_k.
\]

Therefore:

\[
\frac{\partial z^{[3]}_{ik}}{\partial w^{[3]}_{jk}}
=a^{[2]}_{ij}.
\]

The gradient for a weight sums its contribution over all examples:

\[
\frac{\partial \mathcal L}{\partial w^{[3]}_{jk}}
=
\sum_{i=1}^{B}
a^{[2]}_{ij}
\frac{\partial \mathcal L}{\partial z^{[3]}_{ik}}.
\]

Vectorizing this produces:

\[
\boxed{dW^{[3]}=(A^{[2]})^T dZ^{[3]}}
\]

with shapes:

```text
A2.T (64, B) @ dZ3 (B, 10) = dW3 (64, 10)
```

Because each bias is added to every example, its gradient sums the upstream
gradient down the batch dimension:

\[
\boxed{
db^{[3]}
=
\sum_{i=1}^{B}dZ^{[3]}_{i,:}
}
\]

with shape \((1,10)\).

To continue toward the second hidden layer, propagate through the same affine
operation:

\[
\boxed{dA^{[2]}=dZ^{[3]}(W^{[3]})^T}
\]

with shapes:

```text
dZ3 (B, 10) @ W3.T (10, 64) = dA2 (B, 64)
```

### 4.4 Backpropagating through the second ReLU

The scalar ReLU derivative is:

\[
\operatorname{ReLU}'(z)
=
\begin{cases}
1, & z>0,\\
0, & z<0.
\end{cases}
\]

At \(z=0\), ReLU is not differentiable. The implementation chooses derivative
zero, a conventional subgradient choice. Floating-point pre-activations land
at exactly zero infrequently except for already inactive units.

Elementwise application gives:

\[
\boxed{
dZ^{[2]}
=
dA^{[2]}\odot\mathbf{1}[Z^{[2]}>0]
}
\]

with shape \((B,64)\). The Hadamard product \(\odot\) means element-by-element
multiplication. If a unit was negative during the forward pass, its local
derivative is zero and it blocks that example's upstream gradient.

### 4.5 Second-layer parameter gradients

The second affine equation is:

\[
Z^{[2]}=A^{[1]}W^{[2]}+b^{[2]}.
\]

It has the same derivative pattern as the output affine layer:

\[
\boxed{dW^{[2]}=(A^{[1]})^T dZ^{[2]}}
\]

```text
A1.T (128, B) @ dZ2 (B, 64) = dW2 (128, 64)
```

\[
\boxed{
db^{[2]}
=
\sum_{i=1}^{B}dZ^{[2]}_{i,:}
}
\]

```text
sum dZ2 over B rows = db2 (1, 64)
```

The gradient passed to the first hidden layer is:

\[
\boxed{dA^{[1]}=dZ^{[2]}(W^{[2]})^T}
\]

```text
dZ2 (B, 64) @ W2.T (64, 128) = dA1 (B, 128)
```

### 4.6 Backpropagating through the first ReLU

\[
\boxed{
dZ^{[1]}
=
dA^{[1]}\odot\mathbf{1}[Z^{[1]}>0]
}
\]

with shape \((B,128)\).

### 4.7 First-layer parameter gradients

The first affine equation is:

\[
Z^{[1]}=XW^{[1]}+b^{[1]}.
\]

Therefore:

\[
\boxed{dW^{[1]}=X^T dZ^{[1]}}
\]

```text
X.T (784, B) @ dZ1 (B, 128) = dW1 (784, 128)
```

\[
\boxed{
db^{[1]}
=
\sum_{i=1}^{B}dZ^{[1]}_{i,:}
}
\]

```text
sum dZ1 over B rows = db1 (1, 128)
```

The implementation could calculate:

\[
dX=dZ^{[1]}(W^{[1]})^T,
\]

but it does not need \(dX\), because input pixels are data rather than
trainable parameters. Stopping here is not a shortcut in a parameter
gradient; it is the natural boundary of this model's optimization problem.

### 4.8 Complete backward shape audit

| Gradient equation | Shape calculation | Result |
| --- | --- | --- |
| \(dZ^{[3]}=(P-Y)/B\) | \((B,10)\) | \((B,10)\) |
| \(dW^{[3]}=(A^{[2]})^TdZ^{[3]}\) | \((64,B)@(B,10)\) | \((64,10)\) |
| \(db^{[3]}=\sum_i dZ^{[3]}_i\) | sum \((B,10)\) over rows | \((1,10)\) |
| \(dA^{[2]}=dZ^{[3]}(W^{[3]})^T\) | \((B,10)@(10,64)\) | \((B,64)\) |
| \(dZ^{[2]}=dA^{[2]}\odot 1[Z^{[2]}>0]\) | elementwise \((B,64)\) | \((B,64)\) |
| \(dW^{[2]}=(A^{[1]})^TdZ^{[2]}\) | \((128,B)@(B,64)\) | \((128,64)\) |
| \(db^{[2]}=\sum_i dZ^{[2]}_i\) | sum \((B,64)\) over rows | \((1,64)\) |
| \(dA^{[1]}=dZ^{[2]}(W^{[2]})^T\) | \((B,64)@(64,128)\) | \((B,128)\) |
| \(dZ^{[1]}=dA^{[1]}\odot 1[Z^{[1]}>0]\) | elementwise \((B,128)\) | \((B,128)\) |
| \(dW^{[1]}=X^TdZ^{[1]}\) | \((784,B)@(B,128)\) | \((784,128)\) |
| \(db^{[1]}=\sum_i dZ^{[1]}_i\) | sum \((B,128)\) over rows | \((1,128)\) |

Every parameter gradient has exactly the same shape as its parameter. The
`update` method checks that invariant before applying an update.

## 5. Mini-batch gradient descent

For each epoch, `train.py` generates a seeded random permutation of the
training indices. It then walks through that permutation in batches:

```text
for each epoch:
    shuffle the training-example indices
    for each batch:
        P, cache = forward(X_batch)
        loss = cross_entropy(P, y_batch)
        gradients = backward(y_batch, cache)
        each parameter = parameter - learning_rate * its gradient
```

The parameter update is:

\[
\theta \leftarrow \theta-\eta\nabla_\theta\mathcal L,
\]

where \(\eta=0.05\) is the default learning rate.

This is plain mini-batch stochastic gradient descent: no momentum, Adam,
learning-rate scheduler, or regularizer. That choice keeps the causal path
from a derived gradient to a changed parameter completely visible.

The epoch loss is the example-weighted mean of its batch losses. Weighting by
the number of examples matters because the final batch can be smaller than
128. The epoch accuracy similarly totals correct pre-update batch predictions
and divides by the number of training examples. Since parameters change
throughout the epoch, these are online training metrics, not a second
evaluation pass using the final epoch parameters.

## 6. Why these design choices were made

### 6.1 Why two hidden layers?

The requirement is to learn backpropagation through multiple layers. A single
hidden layer would demonstrate one nonlinearity but would not force a
gradient to pass through one learned hidden representation into another.
Two hidden layers make the repeated affine/ReLU chain explicit while staying
small enough to derive and gradient-check.

The widths 128 and 64 are a pragmatic funnel. The first layer has enough units
to learn a varied set of pixel patterns. The second compresses those patterns
before classification. This is not claimed to be an optimal MNIST
architecture; it is a readable architecture with enough capacity for strong
performance on the task.

### 6.2 Why ReLU instead of sigmoid in hidden layers?

For sigmoid,

\[
\sigma'(z)=\sigma(z)(1-\sigma(z)).
\]

Its derivative is at most \(0.25\) and approaches zero when \(z\) is strongly
positive or negative. Multiplying many such factors during backpropagation can
make early-layer gradients vanish. Sigmoid activations are also not
zero-centered and require exponentials.

For active ReLU units, the derivative is exactly one. ReLU therefore avoids
systematically shrinking the upstream gradient on the positive side and is
cheap to compute. Its drawback is the possibility of a "dead" unit that
receives only negative pre-activations and consequently receives zero
gradient. Appropriate initialization and a reasonable learning rate reduce
that risk.

Without any nonlinear activation, the three affine layers would collapse into
one affine transformation:

\[
((XW^{[1]}+b^{[1]})W^{[2]}+b^{[2]})W^{[3]}+b^{[3]}
=XW'+b'.
\]

Depth alone would add no expressive power. ReLU is what lets the network
represent piecewise-linear nonlinear decision boundaries.

### 6.3 Why softmax at the output?

MNIST has exactly one correct class among ten mutually exclusive classes.
Softmax couples the ten outputs into one normalized categorical distribution.
Increasing one class's relative logit reduces the probability mass available
to the others.

Ten independent sigmoids would instead model ten independent Bernoulli
events. That is appropriate for multi-label problems in which several labels
can be true simultaneously, but it does not encode the mutually exclusive
structure of digit classification.

Softmax paired with categorical cross-entropy also yields the especially clean
gradient \(P-Y\), which is both efficient and instructive.

### 6.4 Why normalize pixels to [0, 1]?

Raw pixel values up to 255 make first-layer dot products and their gradients
much larger. Normalization gives all features a consistent scale, makes the
initialization assumptions more reasonable, and permits a useful learning
rate without enormous updates.

This implementation divides by 255 but does not subtract the training-set
mean or divide by its standard deviation. Standardization could improve
conditioning, but \([0,1]\) scaling keeps the input transformation transparent
and is sufficient for this educational MNIST model.

### 6.5 Why He initialization for the ReLU layers?

Suppose a unit has `fan_in` independent inputs with approximately zero mean.
For:

\[
z=\sum_{j=1}^{\text{fan\_in}}w_ja_j,
\]

the variance is approximately:

\[
\operatorname{Var}(z)
\approx
\text{fan\_in}\operatorname{Var}(w)\operatorname{Var}(a).
\]

ReLU discards the negative half of a roughly symmetric pre-activation
distribution, reducing the transmitted second moment. He initialization
compensates by choosing:

\[
\operatorname{Var}(w)=\frac{2}{\text{fan\_in}},
\qquad
w\sim\mathcal N\left(0,\frac{2}{\text{fan\_in}}\right).
\]

The code implements this as a standard normal sample multiplied by
\(\sqrt{2/\text{fan\_in}}\) for `W1` and `W2`. This helps activations and
gradients remain at usable scales as they move through ReLU layers.

`W3` feeds a linear logit layer rather than another ReLU. It uses
Xavier-style scaling \(\sqrt{1/\text{fan\_in}}\), avoiding the extra factor of
two meant to compensate for ReLU's zeroed half.

### 6.6 Why not initialize all weights to zero?

If every incoming weight of two units is identical, those units produce the
same activation, receive the same gradient, and remain identical after every
update. With all-zero weights, the units in each hidden layer cannot break
this symmetry; 128 nominal units act like copies of one unit. Random weights
give different units different starting directions.

Zero **biases** are safe because random weights have already broken the
symmetry. Biases do not all need different initial values.

### 6.7 Why not use arbitrary unscaled random weights?

Very small weights can make activations and gradients shrink toward zero.
Very large weights can make activations, logits, and gradients explode.
The correct scale depends on how many inputs are being summed. He/Xavier
initialization explicitly accounts for `fan_in`; an arbitrary standard normal
does not.

### 6.8 Why a learning rate of 0.05?

For normalized MNIST inputs, He-initialized weights, cross-entropy, and plain
mini-batch SGD, 0.05 is a reasonable starting scale: large enough to make
visible progress in ten epochs but not so large that updates usually jump
across useful regions of the loss surface.

It is a hyperparameter, not a mathematical constant. Evidence of a rate that
is too high includes an oscillating or increasing loss and non-finite values.
Evidence of a rate that is too low is a smooth but extremely slow decrease.
Changing batch size or input scaling can change the useful learning-rate
range.

### 6.9 Why a batch size of 128?

A batch of 128 provides vectorized matrix multiplications large enough to use
NumPy efficiently while applying roughly 469 updates per full 60,000-example
epoch. It averages enough examples to reduce the extreme noise of single-
example SGD but retains more update opportunities and less memory use than
full-batch gradient descent.

The last batch may contain fewer than 128 examples. The backpropagation code
uses its actual length \(B\), so its mean gradient is scaled correctly.

### 6.10 Why ten epochs?

Ten epochs give this small dense network multiple passes over MNIST without
turning the project into a long hyperparameter search. The training curves,
not the number ten itself, should guide further training. If loss is still
falling meaningfully, more epochs may help. If training accuracy rises while
held-out performance stalls or worsens, more training may amplify overfitting.

### 6.11 Why `float32` for normal training and `float64` for gradient checks?

`float32` halves parameter and activation memory relative to `float64` and is
adequate for ordinary MNIST training. Finite-difference gradient checking
subtracts two nearly equal loss values. That subtraction can lose significant
precision, so the tiny test network deliberately uses `float64`.

### 6.12 Why deterministic seeds?

Initialization and batch order affect the exact optimization trajectory.
Using a seed makes a run reproducible enough to debug. It does not prove a
result is robust. A stronger experiment would repeat training with several
seeds and report the distribution of test accuracy.

## 7. Evaluation and generated evidence

The 10,000-example MNIST test split is held out from parameter updates. After
training, the final model predicts each test example and reports three views
of performance.

### 7.1 Overall accuracy

\[
\text{accuracy}
=
\frac{\text{number of correct predictions}}
{\text{number of test examples}}.
\]

This single number is convenient but can hide class-specific failures.

### 7.2 Confusion matrix

The matrix \(C\) uses **true classes as rows** and **predicted classes as
columns**:

\[
C_{ij}
=
\#\{\text{examples with true class }i
\text{ predicted as class }j\}.
\]

The diagonal contains correct predictions. An off-diagonal entry exposes a
specific confusion, such as true 5s predicted as 3s. Row sums equal the number
of test examples belonging to each true digit. The plot labels the axes to
make this orientation explicit.

### 7.3 Per-class accuracy

For digit \(k\):

\[
\text{class accuracy}_k
=
\frac{C_{kk}}{\sum_j C_{kj}}.
\]

This is the recall for that class: of all true \(k\) examples, what fraction
were recognized as \(k\)? It can reveal a weak digit even when overall
accuracy is strong.

### 7.4 Training curves

`training_curves.png` has one panel for mean training cross-entropy and one
for training accuracy. Healthy learning usually shows loss trending downward
and accuracy trending upward. A curve is diagnostic evidence, not proof that
backpropagation is correct; the numerical gradient test supplies a more
direct check of derivatives.

### 7.5 Verified default run

The default configuration was executed on all 60,000 training examples and
evaluated on all 10,000 test examples. Training loss decreased every epoch,
from 0.5823 in epoch 1 to 0.0976 in epoch 10. Online training accuracy rose
from 83.94% to 97.22%, and final test accuracy was 97.01%.

Per-class test accuracy ranged from 95.24% for digit 9 to 98.88% for digit 0.
The confusion matrix contains exactly 10,000 examples. The raw values and
full-precision metrics are saved in `artifacts/metrics.json`; the two PNG
files provide the requested visual evidence.

## 8. Computational complexity

For one batch, dense matrix multiplication dominates the forward pass:

\[
O\left(
B(784\cdot128 + 128\cdot64 + 64\cdot10)
\right).
\]

The activation functions and bias additions add:

\[
O(B(128+64+10)),
\]

which is smaller than the matrix-multiplication work.

Backpropagation performs matrix multiplications of comparable sizes:
`A2.T @ dZ3`, `dZ3 @ W3.T`, `A1.T @ dZ2`, `dZ2 @ W2.T`,
`X.T @ dZ1`, and, conceptually, propagation through each layer. Its time
complexity is therefore the same order as the forward pass, with a larger
constant factor.

Parameter memory is:

\[
O(784\cdot128+128\cdot64+64\cdot10).
\]

The training-time activation cache is:

\[
O(B(784+128+64+10)).
\]

Changing the batch size changes activation memory linearly but does not change
the number of model parameters.

## 9. How the numerical gradient check audits backpropagation

For a scalar parameter \(\theta\), the centered finite-difference estimate is:

\[
\frac{\partial\mathcal L}{\partial\theta}
\approx
\frac{
\mathcal L(\theta+\epsilon)-\mathcal L(\theta-\epsilon)
}{2\epsilon}.
\]

`tests/test_network.py` constructs a small network with the same sequence of
operations as the MNIST network, uses `float64`, and applies this estimate to
**every** weight and bias. It compares the resulting arrays with the
analytical gradients from `backward`.

This is independent of the chain-rule formulas in `backward`: it uses only the
definition of a derivative and repeated forward evaluations. Agreement gives
strong evidence that the vectorized gradients are correct.

The check is not run on the 109,386-parameter MNIST model because it requires
two forward passes per parameter. The smaller network exercises the identical
formulas at practical cost. ReLU is nondifferentiable at exactly zero, so a
gradient check can fail if a perturbation crosses zero; deterministic random
test data avoids that edge case here.

## 10. What PyTorch autograd would do automatically

The following table maps this repository's manual work to a typical
production framework:

| This implementation | PyTorch abstraction |
| --- | --- |
| Allocate `W1`, `b1`, `W2`, `b2`, `W3`, `b3` arrays | `nn.Linear` modules create registered `Parameter` tensors |
| Choose He/Xavier scales and fill arrays | `torch.nn.init` or module defaults |
| Write every matrix multiply and bias addition | Calling each layer's `forward` |
| Cache `X`, `Z1`, `A1`, `Z2`, `A2`, `P` manually | Autograd graph nodes save tensors needed by backward functions |
| Implement stable softmax | Usually pass logits directly to `CrossEntropyLoss` |
| Select correct-class probabilities and take logs | Fused, numerically stable `CrossEntropyLoss` |
| Derive and code `dZ3 = (P - Y) / B` | Loss node's backward rule |
| Derive and code all six parameter gradients | `loss.backward()` traverses the dynamic graph |
| Store gradients in a dictionary | Gradients accumulate in each parameter's `.grad` |
| Apply `parameter -= learning_rate * gradient` | `torch.optim.SGD.step()` |
| Manually avoid retaining unnecessary evaluation caches | `torch.no_grad()` and graph-lifetime management |
| Save arrays and metadata with `np.savez` | `state_dict()` and `torch.save()` |
| Run on CPU through NumPy | Tensor devices and optimized CPU/GPU kernels |

Autograd does not remove the chain rule. It records the operations performed
on tensors and associates each operation with a local backward rule. When
`loss.backward()` is called, the engine traverses that graph in reverse
topological order, repeatedly multiplying/accumulating upstream gradients just
as this implementation does by hand.

For example, PyTorch's matrix-multiplication backward rule still computes the
equivalents of:

\[
dW=A^TdZ
\qquad\text{and}\qquad
dA=dZW^T.
\]

The difference is who writes, schedules, and validates those operations.

Autograd is useful at scale because real models can have hundreds or thousands
of operations, shared parameters, branches, residual connections, and dynamic
control flow. Hand-maintaining a matching backward function becomes
error-prone whenever the forward graph changes. A framework also supplies:

- highly optimized and fused kernels;
- accelerator placement and distributed execution;
- mixed-precision training and loss scaling;
- mature optimizers and learning-rate schedulers;
- gradient accumulation, hooks, checkpointing, and profiling;
- standardized serialization and module composition.

The abstraction has costs. It can retain tensors unexpectedly, accumulate
gradients if they are not cleared, hide numerical-stability decisions, and
make shape or graph-lifetime bugs less obvious to a learner. Building this
manual version makes the framework's contract understandable: every automatic
gradient should correspond to a local derivative and a chain-rule path that
could, in principle, be written as the equations above.

## 11. Likely Interview Questions

### 1. Why are nonlinear activations necessary? What would happen if both ReLUs were removed?

**Model answer:** A composition of affine functions is still affine. If the
ReLUs were removed, the logits would be:

\[
Z^{[3]}
=
((XW^{[1]}+b^{[1]})W^{[2]}+b^{[2]})W^{[3]}+b^{[3]}
=XW'+b'
\]

for some combined \(W'\) and \(b'\). The 109,386-parameter network would then
have no more representational class than a single multinomial logistic
regression layer. ReLU changes which affine region applies to an example, so
the model can construct nonlinear, piecewise-linear decision boundaries.

Depth becomes useful because the second layer can compose features selected by
the first layer. Without nonlinearities between layers, the factorization may
change optimization but not the set of functions representable at inference.

### 2. Why use ReLU rather than sigmoid for the hidden layers?

**Model answer:** Sigmoid saturates. Its derivative
\(\sigma(z)(1-\sigma(z))\) is at most 0.25 and becomes close to zero for large
positive or negative inputs. When those derivatives are multiplied across
layers, early gradients can vanish. ReLU's derivative is one on its positive
side, so it does not systematically shrink active-path gradients.

ReLU is also computationally cheap and produces sparse activations. Its main
risk is dead units: a unit that remains negative for every example receives
zero gradient. He initialization and a non-destructive learning rate help. If
dead ReLUs became measurable, I would consider Leaky ReLU, which has a small
negative-side slope.

### 3. What is the purpose of softmax, and why not choose the largest logit directly during training?

**Model answer:** Argmax is sufficient to choose a class at inference, but it
is piecewise constant and has zero or undefined derivatives, so it provides no
useful training signal. Softmax converts relative logits into a differentiable
probability distribution.

Cross-entropy then supplies a smooth objective that rewards probability on the
correct class. The combined derivative \(p-y\) adjusts every class: it lowers
the correct class's loss by raising its logit and lowers incorrect
probabilities by pushing their logits down relative to it.

### 4. Derive the gradient of softmax plus cross-entropy with respect to a logit.

**Model answer:** For one example,
\(L=-\sum_j y_j\log p_j\) and
\(\partial p_j/\partial z_k=p_j(\delta_{jk}-p_k)\). Applying the chain rule:

\[
\frac{\partial L}{\partial z_k}
=-\sum_j y_j\frac{1}{p_j}
p_j(\delta_{jk}-p_k)
=-\sum_jy_j(\delta_{jk}-p_k)
=-y_k+p_k\sum_jy_j
=p_k-y_k.
\]

For mean batch loss I divide by \(B\), giving
\(dZ^{[3]}=(P-Y)/B\). The code constructs this by copying the probability
matrix, subtracting one at each true-class index, then dividing by batch size.

### 5. What happens if all weights are initialized to zero?

**Model answer:** Units in the same layer become symmetric. They compute
identical outputs, receive identical gradients, and remain identical after
updates. A layer with 128 units therefore behaves like repeated copies of one
unit and cannot learn diverse features.

Random weights break the symmetry. Zero biases are still safe because the
random incoming weights already distinguish units. The issue is not that a
zero number can never change; it is that identically initialized units receive
identical learning signals.

### 6. Why does He initialization use a variance of \(2/\text{fan\_in}\)?

**Model answer:** A weighted sum over `fan_in` roughly multiplies activation
variance by `fan_in * Var(weight)`. ReLU then removes the negative half of a
roughly symmetric distribution, reducing the transmitted second moment. A
weight variance of \(2/\text{fan\_in}\) compensates for that loss and helps
keep signal magnitudes stable through ReLU layers.

The output layer is not followed by ReLU, so this implementation uses
Xavier-style \(1/\text{fan\_in}\) variance there. Initialization does not
guarantee perfect distributions, but it is a principled improvement over an
unscaled normal distribution.

### 7. Where could vanishing or exploding gradients appear in this architecture?

**Model answer:** In backpropagation, `dA2 = dZ3 @ W3.T` and
`dA1 = dZ2 @ W2.T` repeatedly multiply gradients by weight matrices. If their
singular values systematically contract vectors, early-layer gradients
vanish; if they expand vectors, gradients explode. ReLU masks can further
erase coordinates, while active ReLU coordinates have derivative one.

With only two hidden layers this risk is smaller than in a very deep network,
but it is still observable. I would inspect gradient norms for `W1`, `W2`, and
`W3`, activation distributions, and the fraction of active ReLUs. He
initialization addresses initial scale; normalization layers, residual
connections, clipping, or architecture changes may be needed in deeper
systems.

### 8. What is a dead ReLU, and how would you diagnose it here?

**Model answer:** A ReLU unit is dead if its pre-activation is negative for all
relevant inputs. Its output is always zero and the derivative mask
`Z > 0` is always false, so it receives no gradient and cannot recover under
ordinary gradient descent.

I would measure, for each hidden unit, the fraction of examples with positive
`Z1` or `Z2`. A unit with a persistent activation rate of zero is dead. Common
causes are a large learning rate, poorly scaled initialization, or bias shifts.
Possible remedies are lowering the learning rate, checking input scaling, or
using Leaky ReLU.

### 9. Why is the bias gradient a sum over the batch rather than a matrix multiplication?

**Model answer:** The same bias component is added to every row:
\(z_{ik}=\ldots+b_k\), so
\(\partial z_{ik}/\partial b_k=1\). The chain rule therefore adds the upstream
gradient from every example:

\[
\frac{\partial L}{\partial b_k}
=\sum_i\frac{\partial L}{\partial z_{ik}}.
\]

`keepdims=True` preserves shape `(1, units)` so the gradient matches the bias
array and the update cannot silently rely on a different broadcasting shape.

### 10. Why is the batch-size division applied in `dZ3` but not again in each `dW`?

**Model answer:** The loss is a mean, so its derivative has one factor of
\(1/B\). Once `dZ3` contains that factor, every downstream gradient obtained
by the chain rule already contains it. Dividing `dW3`, `dW2`, or `dW1` again
would scale gradients by additional powers of \(1/B\) and make updates
incorrectly small.

An alternative convention is to begin with an unnormalized `P-Y`, form sums,
and divide each final parameter gradient once. Both are valid if consistent;
this implementation normalizes at the start of backpropagation.

### 11. How does the numerical gradient check work, and what can make it misleading?

**Model answer:** It estimates each scalar derivative with centered finite
differences:

\[
\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}.
\]

That estimate is compared with the corresponding analytical backprop value.
It is independent of the derivative implementation and is therefore a strong
debugging tool.

If epsilon is too large, truncation error makes it a poor local derivative; if
too small, floating-point cancellation dominates. ReLU is nondifferentiable
at zero, so a perturbation crossing zero can legitimately disagree with the
chosen subgradient. Gradient checking should use `float64`, deterministic
small data, and relative plus absolute tolerances. It tests gradients, not
generalization or training hyperparameters.

### 12. What is the computational complexity of one forward pass?

**Model answer:** For batch size \(B\), the dense products dominate:

\[
O(B(784\cdot128+128\cdot64+64\cdot10)).
\]

Bias additions, ReLUs, and softmax are
\(O(B(128+64+10))\), which is lower order for these widths. Backpropagation is
the same asymptotic order because it performs comparable matrix
multiplications for parameter and activation gradients.

Parameter memory is independent of batch size, while cached activation memory
grows linearly with \(B\).

### 13. How would you modify this network for a regression problem?

**Model answer:** I would change the output width to the number of continuous
targets and remove softmax. For ordinary real-valued regression, the output
activation would be linear. A common loss is mean squared error:

\[
L=\frac{1}{B}\sum_i\|\hat y_i-y_i\|^2.
\]

Its output gradient is proportional to
\(2(\hat Y-Y)/B\). The hidden-layer backprop equations remain the same; only
the output interpretation, loss, and initial upstream gradient change. I
would also choose metrics appropriate to the target, such as MAE or RMSE,
rather than accuracy and a confusion matrix.

### 14. How would you modify it for binary classification?

**Model answer:** One conventional design uses one output logit, a sigmoid
activation, and binary cross-entropy. The combined derivative with respect to
the logit is again prediction minus target, divided by batch size. Prediction
uses a threshold such as 0.5.

Two-output softmax also works, but one sigmoid output uses fewer parameters
and directly represents \(P(y=1\mid x)\), with \(P(y=0\mid x)=1-P(y=1\mid x)\).
For multi-label classification I would use one sigmoid per independent label,
not softmax.

### 15. How would you detect and reduce overfitting?

**Model answer:** I would reserve a validation set and plot training versus
validation loss and accuracy. Overfitting appears when training performance
continues improving while validation loss worsens or validation accuracy
stalls. The test set should remain untouched until final evaluation.

Possible responses include early stopping, L2 weight decay, dropout, data
augmentation, reducing model capacity, or collecting more data. Each changes
the educational scope: L2 adds \(2\lambda W\) to weight gradients, while
dropout requires a training-only random mask and corresponding scaling.

### 16. Why is looking only at overall accuracy insufficient?

**Model answer:** Overall accuracy weights classes by their frequency and hides
which mistakes occur. A model could perform poorly on one class yet retain a
high aggregate score, especially with imbalance. Per-class accuracy exposes
the recall of each digit.

The confusion matrix goes further by showing where errors go. For example,
poor recall for 5 is one fact; seeing that most missed 5s become 3s suggests a
specific visual ambiguity and a direction for error analysis.

### 17. Why should the test set not be inspected repeatedly while choosing hyperparameters?

**Model answer:** Decisions based on test performance leak information from
the test set into model selection. Even without training directly on its
labels, repeated choices optimize toward that particular sample, so the final
score becomes optimistic.

The proper workflow uses training data for parameter updates, validation data
for architecture and hyperparameter choices, and the test set once for final
unbiased evaluation. This project uses fixed educational defaults and reports
the official test split after training; a serious hyperparameter study should
split validation data from the training set.

### 18. Why subtract the largest logit before exponentiating?

**Model answer:** Softmax is invariant to adding or subtracting a common
constant from every logit in a row. Subtracting the maximum makes every shifted
logit non-positive and the largest exponential exactly one. This prevents
overflow without changing the mathematical result.

Underflow of extremely negative shifted logits to zero is usually benign: it
means their probabilities are negligible. The loss additionally clips the
selected probability before `log` to avoid `log(0)` in finite precision. A
production fused cross-entropy generally uses a log-sum-exp formulation for
even stronger stability.

### 19. What does the confusion-matrix orientation mean in this code?

**Model answer:** Rows are true digits and columns are predicted digits.
`C[5, 3]` counts images that really are 5 but were predicted as 3. A row sum is
the number of test examples for that true class; a column sum is the number
of examples predicted as that class.

Per-class accuracy divides the diagonal cell by its row sum, so it is class
recall. Stating the orientation matters because some libraries transpose it,
which would change a row-normalized interpretation from recall-like to
precision-like.

### 20. What exactly does autograd save you from writing, and what must you still understand?

**Model answer:** Autograd records forward operations, stores values needed by
their backward rules, traverses the graph in reverse, accumulates gradients
for shared parameters, and handles complex branching. Optimizer classes then
apply updates. This removes the need to maintain a separate handwritten
backward function whenever the model changes.

It does not choose a valid objective, correct shapes, stable formulation,
initialization, data split, or evaluation protocol. I still need to understand
the chain rule to interpret `.grad`, diagnose vanishing/exploding gradients,
avoid accidental graph retention or gradient accumulation, and verify that
the implemented computation represents the intended model.

### 21. Why might training accuracy in the epoch log differ from evaluating the final model on the full training set?

**Model answer:** The logged epoch accuracy is accumulated from batches before
each batch's update. Early batches are evaluated with earlier parameter
values; later batches use later values. It is an online summary of the
training trajectory during that epoch.

A separate full-training-set evaluation after the epoch would use one frozen
final parameter state and could therefore differ. The online metric avoids an
extra full forward pass and still satisfies trend monitoring, but this
distinction should be remembered when comparing numbers.

### 22. What changes if the batch size is doubled?

**Model answer:** Each gradient averages more examples, so its stochastic
variance generally falls. There are half as many updates per epoch, activation
memory roughly doubles, and each matrix multiplication becomes larger. Wall
clock behavior depends on hardware and BLAS efficiency.

The useful learning rate may also change. Because this implementation averages
rather than sums gradients, doubling the batch does not mechanically double
gradient magnitude, but lower noise and fewer updates can justify retuning the
rate. Batch size is therefore both a statistical and systems hyperparameter.

## 12. Manual verification checklist

When reviewing the project after studying neural networks, do not rely only on
the fact that it trains. Perform these independent checks:

1. **Shape audit:** Choose a batch size such as \(B=32\). Write every forward
   and backward shape on paper and confirm it against the table in Sections 2
   and 4.8 and the arrays cached by `forward`.
2. **One tiny forward pass:** Create a network with 2 inputs, hidden widths 2
   and 2, and 2 outputs. Set small integer weights and biases by hand. Compute
   `Z1`, `A1`, `Z2`, `A2`, logits, softmax, and loss with a calculator, then
   compare with the code.
3. **One weight derivative:** On that same tiny network, manually compute the
   chain-rule path from loss to one element of `W1`. Confirm it matches
   `backward()["W1"]` at that position.
4. **Finite difference:** Perturb that chosen weight by \(+\epsilon\) and
   \(-\epsilon\). Verify the centered finite-difference slope approaches the
   analytical gradient as epsilon is reduced to a sensible range.
5. **Softmax invariance and stability:** Add the same large constant to every
   logit in one row. Confirm probabilities do not change and remain finite.
6. **Symmetry experiment:** Temporarily set every weight to zero. Run one
   update and verify that units within a layer receive identical gradients,
   demonstrating why zero weight initialization fails.
7. **Batch averaging:** Duplicate every example in a batch. Confirm the mean
   loss and gradients remain the same rather than doubling.
8. **Confusion-matrix accounting:** Confirm its total is exactly the number of
   evaluated test examples, each row sum matches the true-class count, and
   each reported per-class accuracy equals diagonal divided by row sum.
9. **Learning sanity check:** Train on a very small subset until the network
   can overfit it. Failure to reduce training loss strongly suggests a problem
   in the gradients, update sign, learning rate, or data pipeline.
10. **Held-out evaluation:** Confirm `test_inputs` and `test_labels` never
    appear in the training loop and are used only after the final update.
