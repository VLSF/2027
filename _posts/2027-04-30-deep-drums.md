---
layout: distill
title: You Can Hear the Shape of a Drum with Deep Learning*
description: >-
  *after redefining a few terms in this sentence<br>
  Using Mark Kac's famous question—“Can one hear the shape of a drum?”—we give an accessible introduction to inverse problems through the lens of deep learning. Because inverse problems often lack a unique answer, we first have to clarify what a solution even means. That leads directly to regularization and probabilistic approaches, which we explore through methods ranging from basic regression and optimization to Metropolis-Hastings, conditional diffusion, flow matching, and guided generation.

date: 2027-04-30
future: true
htmlwidgets: true
hidden: true

# Mermaid diagrams
mermaid:
  enabled: true
  zoomable: true

# Anonymize when submitting
# authors:
#   - name: Anonymous

authors:
  - name: Anonymous

# must be the exact same name as your blogpost
bibliography: 2027-04-30-deep-drums.bib

# Add a table of contents to your post.
#   - make sure that TOC names match the actual section names
#     for hyperlinks within the post to work correctly.
#   - please use this format rather than manually creating a markdown table of contents.
toc:
  - name: Introduction
  - name: Can One Hear the Shape of a Drum?
  - name: Parametrizations, symmetries and architectures
  - name: "Warm-up: hearing triangular drums"
  - name: Isospectral drums of Buser, Conway, Doyle, and Semmler
  - name: Triangular drums with incomplete information
  - name: Closing remarks

---

<style>
  ul.tight-list li {
    margin-bottom: 5px;
    line-height: 1.5;
  }

  d-article h2 {
    font-weight: 400 !important;
    font-size: 1.9rem !important;
    line-height: 1.25 !important;
    border-bottom: none !important;
    padding-bottom: 0 !important;
  }

  .question-box {
      margin-left: 5.0rem;
      padding: 0.75rem 1.25rem;
      background-color: rgba(120, 140, 220, 0.12);
      border-left: none !important;
      border-radius: 6px;
      font-style: normal;

      /* Width & Height controls */
      width: 74%;
      max-width: 700px;
    }

  .question-box p:last-child {
      margin-bottom: 0 !important;
  }

</style>

## Introduction

Deep generative models for scientific inverse problems are on the rise. Many exciting new benchmarks are being published left and right <d-cite key="zheng2025inversebench,yao2026posteriorbench"></d-cite>. Dr. Katherine Bouman just gave a great ICLR26 talk on [how to take a picture of a black hole](https://iclr.cc/virtual/2026/invited-talk/10020868). Meanwhile, Midjourney put out [a speculative vision of a full-body ultrasound device](https://www.midjourney.com/medical/blogpost), prompting Ben Recht to write [a grumpy reply](https://www.argmin.net/p/all-data-is-good-data). ArenaPhysics released [a foundation model, Marconi-0,](https://www.arenaphysica.com/publications/rf-studio) for the synthesis of electromagnetic devices. And the authors of a recent [guest post on Anthropic's blog](https://www.anthropic.com/research/teaching-ai-to-build-scientific-models) declared simulation-based inference the future of scientific discovery in the age of AI agents.

With all this commotion, we thought it made sense to step back and offer a brief introduction to scientific inverse problems.

As a running example, we use a famous inverse problem from spectral geometry: reconstructing the shape of a domain from the spectrum of the Laplacian, or, as Lipman Bers put it, *hearing the shape of a drum*.

The problem is aesthetically appealing, features a rich geometric structure with challenging symmetries, and, most importantly, provably has no solution. Sure, that won't stop us---data scientists, deep learners, and AI researchers---from actually solving it anyway with deep generative models.

## Can one hear the shape of a drum?

In 1966, Mark Kac published a paper with that exact title <d-cite key="6d1fe8e1-9a0d-30f4-aeb4-baa6cceccb15"></d-cite>. Consider a membrane $\Gamma$ that is clamped at the boundary $\partial \Gamma$, which we call a drum. If we hit the drum, the vertical displacement $F(x, y, t)$ of its surface follows the standard wave equation

$$
\frac{\partial^2 F(x, y, t)}{\partial t^2} = c^2 \left(\frac{\partial^2 F(x, y, t)}{\partial x^2}+\frac{\partial^2 F(x, y, t)}{\partial y^2}\right), (x, y) \in \Gamma, \left.F(x, y, t)\right|_{(x, y) \in \partial\Gamma} = 0,
$$

where $c$ is the wave speed, depending on the material and the tension of the drum. This physical motion creates the drum's sound. A particularly convenient way to analyze all possible vibrations is to study *pure tones*, given by solutions of the form $F(x, y, t) = \phi_{\omega}(x, y) e^{i\omega t}$. For pure tones, the equation reduces to an eigenproblem:

$$
-\frac{\partial^2 \phi_i(x, y)}{\partial x^2} -\frac{\partial^2 \phi_i(x, y)}{\partial y^2} = \lambda_i \phi_i(x, y),(x, y) \in \Gamma, \left.\phi_i(x, y)\right|_{(x,y)\in\partial\Gamma} = 0.
$$

"Can one hear the shape of a drum?" is a poetic summary of a formal mathematical question:
> Can one find a boundary $\partial\Gamma$, given a complete spectrum $\lambda_1 \leq \lambda_2 \leq \dots$ of the Laplacian spectral problem?
{: .question-box}

Can we *actually* hear how the drum will sound if we compute the spectrum $\lambda_1 \leq \lambda_2 \leq \dots$ somehow? Yes, we can! Thanks to a neat demonstration by [Basel Ashraf](https://github.com/BaselAshraf81/eigendrum).
<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/side-by-side-drums.html' | relative_url }}"
    width="100%"
    height="410"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="Circle and triangle">
  </iframe>
</d-figure>
Of course, in the real world, the sound will depend on many other messy details, like the material and the tension of the drum's membrane, where and how one hits it, and the state of the ambient air. We will ignore all that, as mathematicians do, and strictly focus on the reconstruction of the boundary shape $\partial\Gamma$ from the spectrum $\lambda_1 \leq \lambda_2 \leq \dots$. This is our inverse problem.

While the inverse problem is notoriously difficult, the forward problem is fairly straightforward. We need it for certain methods (like Markov Chain Monte Carlo), for dataset collection, and for evaluation. We won't use the specifics of how the forward problem is solved in the rest of the blog post, so this part is optional.

<details class="tech-details" style="background: rgba(120, 140, 220, 0.12) !important; background-color: rgba(120, 140, 220, 0.12) !important; border: none !important; border-radius: 6px !important; padding: 0.75rem 0.75rem !important;" markdown="1">
<summary style="background: transparent !important; background-color: transparent !important; cursor: pointer; font-weight: 400;">Solution of the forward problem: computing the spectrum of the drum from its boundary</summary>

Let $\Gamma$ be the polygon enclosed by the drum's boundary. We start with $-\Delta u = \lambda u$ in $\Gamma$ and $u=0$ on $\partial \Gamma$. We divide $\Gamma$ into triangles. For each interior mesh vertex $p_i$, we define a basis function $\psi_i$ by setting its value to one at $p_i$ and to zero at every other vertex, then linearly interpolating those values over each triangle. The two triangles sharing an edge interpolate the same endpoint values, so $\psi_i$ is continuous across the mesh. It vanishes along each boundary edge because both endpoint values are zero.

On a mesh of size $h$, we approximate a vibration mode $u$ by a linear combination of these basis functions. The unknown coefficients $u_i$ give the values of the approximate mode at the interior mesh vertices.

$$
u_h(x,y)=\sum_i u_i\,\psi_i(x,y),
\qquad u_i=u_h(p_i).
$$

Multiplying the differential equation by a test function $v$ that also vanishes on the boundary and integrating by parts gives the weak formulation

$$
\int_\Gamma \nabla u\cdot\nabla v\,\mathrm dx\,\mathrm dy
=
\lambda\int_\Gamma uv\,\mathrm dx\,\mathrm dy.
$$

The boundary term vanishes since $v=0$ on $\partial \Gamma$. On the mesh, we seek a nonzero mode $u_h$ and its eigenvalue $\lambda_h$. We require the weak equation to hold for every basis function $\psi_i$.

$$
\int_\Gamma \nabla u_h\cdot\nabla\psi_i\,\mathrm dx\,\mathrm dy
=
\lambda_h\int_\Gamma u_h\psi_i\,\mathrm dx\,\mathrm dy.
$$

Expanding $u_h$ in the basis gives one equation for each interior vertex $i$:

$$
\sum_j u_j\underbrace{\int_\Gamma\nabla\psi_i\cdot\nabla\psi_j\,\mathrm dx\,\mathrm dy}_{K_{ij}}
=
\lambda_h\sum_j u_j\underbrace{\int_\Gamma\psi_i\psi_j\,\mathrm dx\,\mathrm dy}_{M_{ij}}.
$$

Collecting these equations gives the generalized eigenvalue problem $K\mathbf u=\lambda_h M\mathbf u$, with stiffness matrix $K$ and mass matrix $M$. The coefficient vector $\mathbf u=(u_1,\ldots,u_n)^T$ determines $u_h$, and $n$ is the number of interior mesh vertices. An eigenvalue $\lambda_h$ of this matrix problem approximates an eigenvalue $\lambda$ of the original drum.

We compute the integrals triangle by triangle. On a triangle $T$ of area $A_T$, let $N_i$ be the linear interpolant with value one at local vertex $i$ and zero at the other two. If local vertex $i$ is the interior mesh vertex $p_j$, then $N_i$ is the restriction of $\psi_j$ to $T$. Since the gradients are constant on $T$, the local stiffness entries are

$$
K^{(T)}_{ij}=A_T\,\nabla N_i\cdot\nabla N_j.
$$

Integrating the products $N_i N_j$ gives

$$
M^{(T)}=\frac{A_T}{12}
\begin{pmatrix}
2&1&1\\
1&2&1\\
1&1&2
\end{pmatrix}.
$$

We assemble the matrices by adding each triangle's entries at the corresponding mesh vertex indices. An entry can receive a contribution only when its two vertices share a triangle, so both matrices are sparse.

The matrix problem has $n$ eigenvalues, counting multiplicities. We order them as $\lambda\_{1,h}\leq\lambda\_{2,h}\leq\cdots$ and retain the $p$ smallest as approximations to the drum's first $p$ eigenvalues.

</details>

So, can one hear the shape of a drum? In full accordance with [the law of headlines](https://en.wikipedia.org/wiki/Betteridge%27s_law_of_headlines), the 1992 article by Gordon, Webb, and Wolpert answered the question with a resounding 'no' <d-cite key="gordon1992isospectral"></d-cite>. There are distinct drums with exactly the same spectra, and a pair of them can be found below.<d-footnote>Why, yes, we know that they sound different!</d-footnote>

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/side-by-side-drums_gww.html' | relative_url }}"
    width="100%"
    height="410"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="Two GWW drums">
  </iframe>
</d-figure>

Perfect reconstruction is mathematically impossible. Now what? Should we abandon all hope? Can we still solve the inverse problem somehow? Before addressing this subtle issue, we will need to discuss a few technicalities. In particular, we should settle what we mean when we say that two drums have different shapes.

## Parametrizations, symmetries and architectures

To keep things simple, we define a drum's shape as a polygon, a list of points $\left(\boldsymbol{r}_1,\dots,\boldsymbol{r}_N\right)$ where neighboring points, as well as the first and the last ones, are joined by an edge. Think of it exactly like a game of connect-the-dots.

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/connect-the-dots.html' | relative_url }}"
      width="100%"
      height="365"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="connect-the-dots parametrisation">
  </iframe>
</d-figure>

The parametrization is non-unique: one can apply a cyclic permutation to the points $\left(\boldsymbol{r}_1,\dots,\boldsymbol{r}_N\right)$ or reverse their order and get the same drum. For a drum with $N$ points, this gives $2N$ equivalent representations. Besides that, the spectrum computed from the Laplace eigenproblem does not change if the drum is shifted, rotated, or reflected.<d-footnote>The cyclic permutations and order reversals form <a href="https://en.wikipedia.org/wiki/Dihedral_group">the dihedral group $D_{N}$</a>, while the shifts, rotations, and reflections form <a href="https://en.wikipedia.org/wiki/Euclidean_group">the Euclidean group $E(2)$</a>.</d-footnote> We consider two drums to have the same shape if they differ only by these symmetries. By that logic, the two mirrored moons below are the exact same drum.

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/connect-the-dots-moons.html' | relative_url }}"
      width="100%"
      height="365"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="connect-the-dots parametrisation">
  </iframe>
</d-figure>

Symmetries complicate the evaluations and design of the architectures. We omit the details in the main text where appropriate and simply write $\left\\|\text{drum}_1 - \text{drum}_2\right\\|$ for the distance between drums, $\mathcal{N}_1: \text{drum}\rightarrow \text{spectrum}$ for the architectures, and so on. The underlying operations are slightly more involved, but you won't need them to understand the inverse problem.

That being said, a working implementation requires welding the symmetries into the metrics and architectures. So, for the readers interested in the nuts and bolts, we included a few technical drop-downs on geometric deep learning.

<details class="tech-details" style="background: rgba(120, 140, 220, 0.12) !important; background-color: rgba(120, 140, 220, 0.12) !important; border: none !important; border-radius: 6px !important; padding: 0.75rem 0.75rem !important;" markdown="1">
<summary style="background: transparent !important; background-color: transparent !important; cursor: pointer; font-weight: 400;">Symmetry groups, invariant and equivariant maps, the distance between drums</summary>

Write the boundary as $X=(\mathbf x_1, \cdots, \mathbf x_N)$. The vertices $\mathbf x_i$, indexed by $i\in\lbrace 1,\ldots,N\rbrace$, appear in the order we encounter them around the drum. The Euclidean group $E(2)$ acts on the coordinates by sending each vertex to

$$
\mathbf x_i'=Q\mathbf x_i + \mathbf t, \quad Q^TQ=I.
$$

Here $Q$ rotates or reflects the drum, and $\mathbf t$ translates it. These transformations preserve all distances between vertices.

The dihedral group $D_N$ acts on the vertex list. We can start at any of the $N$ vertices and walk around the boundary in either direction, giving $2N$ possible orderings. We can move the drum and relabel its vertices independently.

**Invariant and equivariant maps.**

A map $f$ is invariant under a transformation $g$ if $f(gX)=f(X)$. The Dirichlet spectrum is invariant under both groups because moving the drum or relabeling its vertices leaves its eigenvalues unchanged.

A map is equivariant if transforming the input also transforms the output in a prescribed way. For example, let $\boldsymbol\delta_i$ be the displacement vector assigned to vertex $\mathbf x_i$. Rotating or reflecting the drum by $Q$ sends that vector to $Q\boldsymbol\delta_i$. Relabeling the vertices carries each displacement along with its vertex.

**Comparing two drums.**

Let $X$ be a reference drum and $\widehat{X}$ a prediction. We subtract the mean vertex position from each drum and write $\mathbf y_i$ and $\widehat{\mathbf y}\_i$ for the resulting coordinates. For each ordering $\pi \in D_N$ of the predicted vertices, we choose the rotation or reflection $Q\_\pi$ that minimizes

$$
\sum_{i=1}^N \|\mathbf y_i - Q_\pi \widehat{\mathbf y}_{\pi(i)}\|_2^2.
$$

This step is called orthogonal Procrustes alignment. For each ordering, we then divide each aligned displacement by the distance of its reference vertex from the mean vertex position and average the resulting ratios. The reconstruction error is the smallest of these averages.

$$
e(\widehat X,X)
=
\min_{\pi\in D_N}\frac1N
\sum_{i=1}^N
\frac{\bigl\|\mathbf y_i-Q_\pi\widehat{\mathbf y}_{\pi(i)}\bigr\|_2}
{\|\mathbf y_i\|_2}.
$$

Centering removes translations. The alignment accounts for rotations and reflections, and the minimum accounts for vertex order. The denominators come from the reference drum, so exchanging the two drums can change the error.

</details>

<details class="tech-details" style="background: rgba(120, 140, 220, 0.12) !important; background-color: rgba(120, 140, 220, 0.12) !important; border: none !important; border-radius: 6px !important; padding: 0.75rem 0.75rem !important;" markdown="1">
<summary style="background: transparent !important; background-color: transparent !important; cursor: pointer; font-weight: 400;">Ring transformers: invariant and equivariant architectures</summary>

The Ring Transformer takes a closed polygon $X=(\mathbf x_1, \cdots, \mathbf x_N)$ with a fixed number of vertices $N$ and a context vector $\mathbf c$ representing the measured spectrum. It returns an invariant score for the whole polygon and an equivariant displacement vector for each vertex. The score stays the same under the symmetries described above. The displacements rotate and reflect with the polygon, follow their vertices when we relabel them, and stay the same when we translate the polygon.

**Removing dependence on the drum's position and orientation.**

We subtract the mean vertex position from each vertex and build the Gram matrix $G$, whose entries are dot products of the centered vertices.

$$
\overline{\mathbf x}=\frac1N\sum_{j=1}^N\mathbf x_j,
\qquad
\mathbf y_i=\mathbf x_i-\overline{\mathbf x},
\qquad
G_{ij}=\mathbf y_i^T\mathbf y_j.
$$

If we transform every vertex by $\mathbf x^{\prime}\_i=Q\mathbf x_i+\mathbf t$, where $Q$ is a rotation or reflection matrix, the mean follows the same transformation. Centering therefore cancels $\mathbf t$ and gives $\mathbf y^{\prime}\_i=Q\mathbf y_i$. The dot products also stay the same because $Q$ is orthogonal.

$$
G'_{ij}=(Q\mathbf y_i)^T(Q\mathbf y_j)
=\mathbf y_i^TQ^TQ\mathbf y_j
=G_{ij}.
$$

Thus $G$ is invariant under the translations, rotations, and reflections in $E(2)$. It retains the distances between vertices, since $\lVert \mathbf x_i-\mathbf x_j\rVert^2=G\_{ii}+G\_{jj}-2G\_{ij}$. The entries of $G$ are still indexed by vertex labels. Changing the starting vertex shifts both its rows and its columns.

**Constructing the ring tokens.**

A token is a feature vector passed to the Transformer. For vertex $i$, we take row $i$ of $G$ and read it in boundary order starting at $G\_{ii}$ and wrapping around at the end.

$$
\mathbf r_i=(G_{ii},G_{i,i+1},\ldots,G_{i,i+N-1}).
$$

For a triangle (i.e., when $N=3$), the three tokens are $(G\_{11},G\_{12},G\_{13})$, $(G\_{22},G\_{23},G\_{21})$, and $(G\_{33},G\_{31},G\_{32})$. The first entry always refers to the vertex itself, the second to its next neighbor, and so on. If we change the starting vertex by $s$ positions, $G^{\prime}\_{i,i+k}=G\_{i+s, i+s+k}$ and hence $\mathbf r^{\prime}\_i = \mathbf r\_{i+s}$. The whole sequence of tokens shifts, and each token keeps its entries in the same order. We apply a shared learned projection to the $N$ tokens and use a separate projection to create one more token from the context $\mathbf c$.

**Attention with a circulant bias.**

Each attention head computes a score for every pair of tokens. The score for query token $i$ and key token $j$ is

$$
A_{ij}=\frac{\mathbf q_i^T\mathbf k_j}{\sqrt d}+B_{ij},
$$

Here $\mathbf q_i$ and $\mathbf k_j$ are learned projections of the tokens, each of dimension $d$ within the head. For a given query, a softmax over the keys turns the scores into attention weights. The bias $B\_{ij}$ encodes the relative positions of the tokens in the scores.

For two vertex tokens, we use $B\_{ij} = b\_{(j-i) \bmod N}$. Offset $0$ means the same vertex, $1$ means the next vertex along the boundary, and $N-1$ means the previous vertex. The vertex block of $B$ is circulant, meaning each row is the preceding row shifted by one position with wraparound. For $N=3$, the full bias matrix is

$$
B=
\begin{pmatrix}
\gamma&\alpha&\alpha&\alpha\\
\beta&b_0&b_1&b_2\\
\beta&b_2&b_0&b_1\\
\beta&b_1&b_2&b_0
\end{pmatrix}.
$$

The first row and column belong to the context token. It has a bias $\gamma$ for attending to itself, a shared bias $\alpha$ for attending to any vertex, and a shared bias $\beta$ for receiving attention from any vertex. These parameters are learned separately for each attention head and layer.

Under a cyclic relabeling, the indices $i$ and $j$ shift together, so their difference modulo $N$ stays the same. Each pair of vertex tokens keeps its bias, and the biases involving the context token are shared across vertices. The attention weights and their weighted sums follow the relabeling. The remaining operations act on each token in the same way, so the final vertex tokens shift together and the final context token keeps the same value.

**Reading out the two outputs.**

A learned linear layer maps the final context token to the polygon-level output $z$. The context token depends on the vertex coordinates through $G$, so translating, rotating, or reflecting the polygon leaves $z$ unchanged.

A second linear layer is shared across the vertex tokens. It reads $N$ coefficients $a\_{i,k}$ from token $i$, with one coefficient for each step $k$ around the boundary. The output vector at vertex $i$ is

$$
\boldsymbol\delta_i=\sum_{k=0}^{N-1}a_{i,k}\,\mathbf y_{i+k},
$$

where the vertex indices wrap around. For a triangle, this gives

$$
\begin{aligned}
\boldsymbol\delta_1 &= a_{1,0}\mathbf y_1+a_{1,1}\mathbf y_2+a_{1,2}\mathbf y_3,\\
\boldsymbol\delta_2 &= a_{2,0}\mathbf y_2+a_{2,1}\mathbf y_3+a_{2,2}\mathbf y_1,\\
\boldsymbol\delta_3 &= a_{3,0}\mathbf y_3+a_{3,1}\mathbf y_1+a_{3,2}\mathbf y_2.
\end{aligned}
$$

Writing the same triangle in the order $(\mathbf x_2,\mathbf x_3,\mathbf x_1)$ moves the second vertex token into the first position. Its coefficients still multiply $\mathbf y_2,\mathbf y_3,\mathbf y_1$ in that order, so the first output becomes $\boldsymbol\delta^{\prime}\_1=\boldsymbol\delta_2$. The full vector output becomes $(\boldsymbol\delta_2,\boldsymbol\delta_3,\boldsymbol\delta_1)$, and the polygon-level output $z$ stays the same.

A rotation or reflection $Q$ leaves the coefficients $a\_{i,k}$ unchanged and sends each centered vertex vector $\mathbf y_j$ to $Q\mathbf y_j$. Applying this to the sum gives $Q\boldsymbol\delta_i$. A translation leaves the centered vertices unchanged, so it leaves the output vectors unchanged as well.

**Accounting for traversal in both directions.**

Reversing the traversal changes which vertex comes next. For example, in the order $(\mathbf x_1,\mathbf x_2,\mathbf x_3)$, going from $\mathbf x_2$ to $\mathbf x_3$ takes one step along the boundary. In the reversed order $(\mathbf x_3,\mathbf x_2,\mathbf x_1)$, it takes two steps, through $\mathbf x_1$. The attention bias for this pair therefore changes from $b_1$ to $b_2$. In general, if another vertex is $k$ steps ahead in one direction, it is $N-k$ steps ahead in the other.

Reversing the traversal also changes the order of the dot products within each vertex token. Since the biases for different offsets are learned separately, a single pass can depend on the traversal direction. We account for this by running the same network on both vertex orders and averaging its outputs.

Let $R$ reverse a sequence, so $RX=(\mathbf x_N,\ldots,\mathbf x_1)$. With $\mathbf c$ held fixed, write $z(X)$ and $\Delta(X)$ for the polygon-level output and the list of vertex vectors from one pass. We combine the results as

$$
\begin{aligned}
z_{\mathrm{avg}}(X)
&=\tfrac12\bigl(z(X)+z(RX)\bigr),\\
\Delta_{\mathrm{avg}}(X)
&=\tfrac12\bigl(\Delta(X)+R\Delta(RX)\bigr).
\end{aligned}
$$

The vectors in $\Delta(RX)$ are listed in reverse vertex order. Applying $R$ puts them back in the original order, so each average combines two vectors for the same vertex.

Reversing the input exchanges the two passes because reversing twice returns the original order. The polygon-level average therefore stays the same, and the list of averaged vectors reverses along with the vertices.

</details>

## Warm-up: hearing triangular drums

The simplest possible drum is a triangle, so we start by building a dataset of (triangle, the first 30 eigenvalues) pairs.<d-footnote>The setup is a standard one for statistical learning problems: drums are drawn from a distribution $p$, and the task is to reconstruct the drum shape from its spectrum <span style="font-style: italic;">within</span> this distribution. The setup is certainly a much weaker version of Kac's question, but it better corresponds to practical situations anyway. We usually have at least some idea about objects encountered in a real setting, so we encode this knowledge in the distribution $p$.</d-footnote>

A portion of the dataset is shown below.

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/triangles-dataset.html' | relative_url }}"
      width="100%"
      height="370"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="dataset with triangular drums">
  </iframe>
</d-figure>

The problem is to reconstruct the coordinates of three points, given the spectrum. How do we solve it? We start with the first options that come to mind: regression and optimization.

**Regression**

Once we select a model $U_{\theta}$ that maps ${\sf spectrum}\equiv(\lambda_1, \dots, \lambda_p)$ to ${\sf drum}_N\equiv\boldsymbol{r}_1, \dots, \boldsymbol{r}_N$, the regression problem becomes optimizing a loss function:

$$
\theta^\star = \arg\min_{\theta} \mathbb{E}_{\sf drum}\left[\left\|U_{\theta} ({\sf spectrum}) - {\sf drum}\right\|\right].
$$

Once the distance between drums is properly defined (see above), standard first-order methods can be used to find good parameters. As an architecture, we used a transformer, described in the drop-down that follows.

<details class="tech-details" style="background: rgba(120, 140, 220, 0.12) !important; background-color: rgba(120, 140, 220, 0.12) !important; border: none !important; border-radius: 6px !important; padding: 0.75rem 0.75rem !important;" markdown="1">
<summary style="background: transparent !important; background-color: transparent !important; cursor: pointer; font-weight: 400;">Transformer for the regression problem</summary>

The regression model $U\_{\theta}$ takes the $p=30$ eigenvalues of a triangular drum and predicts three vertices $(\widehat{\mathbf x}\_1,\widehat{\mathbf x}\_2,\widehat{\mathbf x}\_3)$. A learned projection maps the entire spectrum to one token with $128$ features. We append three learned vertex tokens, one per output vertex. The model uses the same three initial vectors for every spectrum.

The four tokens pass through five Transformer blocks with four attention heads each. Every token can attend to all four, so the vertex tokens can use the spectrum and exchange information with one another. Each block applies self-attention and a feed-forward network in succession, with normalization before each operation and a residual connection around it. After the last block, we normalize the three vertex tokens and apply the same linear readout to each. The readout gives two coordinates per token, so one evaluation of $U\_{\theta}$ produces one triangle.

**Training with the drum's symmetries.**

The spectrum leaves the triangle's position, orientation, and vertex order undetermined. To compare a prediction with its target, we first subtract the mean vertex position from each. Let $\mathbf y_i$ and $\widehat{\mathbf y}\_i$ denote the centered target and predicted vertices, respectively.

For each of the six vertex orderings $\pi\in D_3$, we use the orthogonal Procrustes alignment described above to obtain the rotation or reflection $Q\_{\pi}$. The loss for one triangle is the smallest relative vertex error over those six orderings.

$$
\mathcal L_{\theta}
=
\min_{\pi\in D_3}
\frac13\sum_{i=1}^3
\frac{\bigl\|\mathbf y_i-Q_\pi\widehat{\mathbf y}_{\pi(i)}\bigr\|_2}
{\|\mathbf y_i\|_2}.
$$

The alignment preserves the size of the predicted triangle. The regression objective above averages this loss over the training examples.

</details>

**Optimization with the exact forward model**

If $F(\boldsymbol{r}_1, \dots, \boldsymbol{r}_N) = (\lambda_1, \dots, \lambda_p)$ is a classical algorithm that solves the forward problem, one can naturally try to find

$$
\begin{split}
    {\sf drum} = &\arg\min_{\boldsymbol{r}_1, \dots, \boldsymbol{r}_N}\left[\sum_{i=1}^{p}\left(\log \widetilde{\lambda}_i - \log \lambda_i \right)^2\right],\\
    &\text{subject to }F(\boldsymbol{r}_1, \dots, \boldsymbol{r}_N) = (\widetilde{\lambda}_1, \dots, \widetilde{\lambda}_p),
\end{split}
$$

given an observed spectrum $(\lambda_1, \dots, \lambda_p)$.<d-footnote>Why the $\log$-loss? It is expected that $\lambda_i \approx i^2$, so without the logarithm, the higher frequencies get a disproportionally large weight.</d-footnote> A familiar gradient-based optimization will do as long as we can estimate the Jacobian of the forward problem $F'$. Two standard approaches are the solution of the adjoint equation and automatic differentiation.<d-footnote>Truth be told, automatic differentiation is often an adjoint equation in disguise <d-cite key="lecun1988theoretical"></d-cite>.</d-footnote>

Computation of $F'$ often becomes the most unpleasant part. For drum shape optimization, the main obstacles are geometric. See the drop-down below for the full story.

<details class="tech-details" style="background: rgba(120, 140, 220, 0.12) !important; background-color: rgba(120, 140, 220, 0.12) !important; border: none !important; border-radius: 6px !important; padding: 0.75rem 0.75rem !important;" markdown="1">
<summary style="background: transparent !important; background-color: transparent !important; cursor: pointer; font-weight: 400;">How we compute the gradient; optimization trajectory example</summary>

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/drum_optimization_animation_semilog_1.html' | relative_url }}"
      width="100%"
      height="685"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="triangle drum optimization example">
  </iframe>
</d-figure>

Short explanation.

</details>

**Optimization with the learned forward model**

When $F'$ is hard to compute for a classical algorithm, a common approach is to replace the forward model with a neural network $G$, since in this case $G'$ is readily available from backpropagation. The inverse problem is solved in two steps:
+ Approximate the forward problem by regression $G \approx F$.
+ Solve the optimization problem $\arg\min_{\boldsymbol{r}\_1, \dots, \boldsymbol{r}\_N}\sum\_{i=1}^{p}\left(\log \widetilde{\lambda}\_i - \log \lambda\_i \right)^2$, where $G(\boldsymbol{r}\_1, \dots, \boldsymbol{r}\_N) = (\widetilde{\lambda}\_1, \dots, \widetilde{\lambda}\_p)$.

Learned models, also called surrogate models or operators, are often much cheaper to evaluate than the exact solver. The caveat is, one needs to know in advance *where* $G$ should approximate $F$. The optimization process will explore the space of inputs, and if for some portion of the space the model is unfaithful ($G \not\approx F$), the results of the optimization can't be trusted. See below for an example.

<details class="tech-details" style="background: rgba(120, 140, 220, 0.12) !important; background-color: rgba(120, 140, 220, 0.12) !important; border: none !important; border-radius: 6px !important; padding: 0.75rem 0.75rem !important;" markdown="1">
<summary style="background: transparent !important; background-color: transparent !important; cursor: pointer; font-weight: 400;">How we train the surrogate model; optimization trajectory examples</summary>

Shape optimization using a surrogate trained on $900$ samples.
<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/drum_optimization_animation_surrogate_1000.html' | relative_url }}"
      width="100%"
      height="685"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="triangle drum optimization example">
  </iframe>
</d-figure>


Shape optimization using a surrogate trained on $5000$ samples.
<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/drum_optimization_animation_surrogate_5000.html' | relative_url }}"
      width="100%"
      height="685"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="triangle drum optimization example">
  </iframe>
</d-figure>

</details>

Let's compare the three methods in an obligatory conference table. The metrics we care about are relative reconstruction error (in percent) and inference time.

| method | min (%) | median (%) | mean (%) | max (%) | time per sample |
| :---: | :---: | :---: | :---: | :---: | :---: |
| regression | $\boldsymbol{0.100}$ | $\boldsymbol{0.574}$ | $\boldsymbol{0.663}$ | $\boldsymbol{2.477}$ | $\boldsymbol{3 \textbf{ ms}}$ |
| optimization, exact | $0.340$ | $1.626$ | $11.426$ | $269.291$ | $12.561 \text{ s}$ |
| optim., learned, $M=900$ | $0.180$ | $3.679$ | $5.233$ | $77.987$ | $0.673 \text{ s}$ |
| optim., learned, $M=5000$ | $\underline{0.121}$ | $\underline{0.723}$ | $\underline{2.669}$ | $\underline{23.268}$ | $\underline{0.672 \text{ s}}$|

<div class="caption">
    Relative error (%) is measured as $\| \text{predicted drum} - \text{target drum}\| / \| \text{target drum} \|$.
</div>

Frustratingly enough, both regression and optimization work well! The difficulty of inverse problems is nowhere to be seen. The reason is that for triangles, the inverse problem is well-posed.

<details class="tech-details" style="background: rgba(120, 140, 220, 0.12) !important; background-color: rgba(120, 140, 220, 0.12) !important; border: none !important; border-radius: 6px !important; padding: 0.75rem 0.75rem !important;" markdown="1">
<summary style="background: transparent !important; background-color: transparent !important; cursor: pointer; font-weight: 400;">How the complete spectrum determines a triangle</summary>

If we know that the drum is a triangle, its complete Dirichlet spectrum determines it up to congruence. The proof recovers three geometric quantities from the spectrum. It also suggests an algorithm to try when we have only finitely many eigenvalues. <d-cite key="grieser2013hearing"></d-cite>

**Where do the three terms come from?**

The eigenvalues that tell us how the drum vibrates also tell us how heat decays on it. In the heat equation, mode $k$ decays by a factor $\exp{(-t\lambda_k)}$. The sum of these decay factors is the heat trace. As $t$ approaches zero, it has the expansion

$$
Z(t)=\sum_{k\geq1}e^{-t\lambda_k}
=\frac{A}{4\pi t}
-\frac{P}{8\sqrt{\pi t}}
+\frac{\pi\sum_i\theta_i^{-1}-1}{24}
+O(e^{-\kappa/t}).
$$

Here $A$ is the area, $P$ the perimeter, and $\theta_i$ the three interior angles.

The three terms come from three local geometries. On the plane, a unit heat pulse at $y$ gives the Gaussian $(4\pi t)^{-1}\exp{(-\lVert x-y\rVert^2/(4t))}$. Its integral over the plane is one. At $x=y$, the exponential is one, so integrating the diagonal value $1/(4\pi t)$ over the triangle gives the area term.

Near a straight edge, we subtract the contribution of a reflected source to make the temperature zero on the boundary. For a point at distance $d$ from the edge, its reflection is $2d$ away, so the diagonal correction contains $\exp{(-(2d)^2/(4t))}=\exp{(-d^2/t)}$. The correction is concentrated within a distance of order $\sqrt{t}$ from the edge. Integrating it across that strip gives the perimeter term.

At a corner, the corresponding local model's contribution depends on its opening angle. Adding the three contributions gives the constant term. <d-cite key="vandenberg1988heat"></d-cite>

With the full spectrum, we can extract the coefficients one by one. Multiplying the trace by $t$ and taking the limit gives the area coefficient. After subtracting the area term, we multiply by $\sqrt{t}$ and take the limit again to get the perimeter coefficient. Subtracting both terms from the trace and taking the limit gives the corner coefficient, from which we recover the sum of the reciprocals of the interior angles.

**Which triplets of coefficients describe a triangle?**

In our numerical experiment, we compute $Z_K(t) = \sum\_{k=1}^K\exp{(-t\lambda_k)}$ at a set of times and fit the three coefficients by least squares. The fitted values give estimates of $A$, $P$, and $G=\sum_i 1/\theta_i$. To recover the angles, we also use the shape invariant $F=P^2/(4A)$, which stays the same when the triangle is scaled.

For a fixed $G>9/\pi$, the possible ordered angle triplets lie on an arc. At one endpoint the two smaller angles are equal, and at the other the two larger angles are equal. The quantity $F$ varies strictly monotonically along the arc, so the endpoints bound the interval of compatible values of $F$. At $G=9/\pi$, the only compatible shape is equilateral. The full set of coefficient triplets is unbounded because the triangle can be scaled. When the fitted coefficients are compatible, we recover the triangle directly from them. For $G>9/\pi$, a one-dimensional root search recovers the angles, and the perimeter fixes the side lengths. We call this procedure strict inversion.

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/heat-trace-feasible-region.html' | relative_url }}"
    width="100%"
    height="390"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="Feasible triangle coefficients and the isosceles boundaries">
  </iframe>
</d-figure>

**Why does the constrained fit give an isosceles triangle?**

What if the unconstrained fit gives coefficients that no triangle can realize? We can still minimize the same trace error over feasible triangles. The least-squares design matrix $X$ has rows $(1/t_j, 1/\sqrt{t_j}, 1)$, and $z$ contains the sampled trace. Writing the unconstrained fit as $\hat c$, we can decompose the squared loss as

$$
L(c)=\|Xc-z\|^2=L(\hat c)+\|X(c-\hat c)\|^2.
$$

The constrained fit finds the feasible triple closest to $\hat c$ in the metric set by the sampled times. If $\hat c$ lies outside the feasible set, a small step from any interior candidate toward it stays feasible and reduces the loss. Any attained minimum with positive size must therefore lie on the boundary.

Scalene triangles give interior points because small changes in their angles and scale can move the three coefficients locally in independent directions. Any nondegenerate triangle on the boundary must therefore be isosceles, with the equilateral case included. This explains why the fallback can return an isosceles triangle for a scalene reference, even if the optimizer searches over all triangles.

**How much heat trace is missing?**

Weyl's law <d-cite key="ivrii2016weyls"></d-cite> says that the eigenvalues grow roughly like $4\pi k/A$, so high modes have an average density of $A/(4\pi)$ per unit of eigenvalue. Starting from the last observed eigenvalue $\lambda_K$, we can integrate the heat weights against that density to estimate the missing tail:

$$
T_K(t)=\sum_{k>K}e^{-t\lambda_k}
\approx \frac{A}{4\pi}\int_{\lambda_K}^\infty e^{-ts}\,ds
=\frac{A}{4\pi t}e^{-t\lambda_K}.
$$

The exponential measures suppression at the cutoff, and the prefactor accounts for the many terms beyond it. Even a tail that is tiny relative to the whole trace can shift the fitted corner coefficient, which is estimated alongside the much larger area and perimeter terms.

We also tried a two-term Weyl correction. It uses the perimeter term in the counting function, $N(s) \approx As/(4\pi)-P\sqrt{s}/(4\pi)$, to refine the tail estimate. We subtract the estimated tail from the three-term model and fit the result to the truncated trace. With the observed cutoff $\lambda_K$ fixed, the correction is linear in $A$ and $P$, so the fit remains a linear least-squares problem.

**Choosing the time window**

Two effects compete. At shorter times, the three-term expansion is more accurate, and the missing modes carry more weight. For a candidate lower endpoint, let $x=t\_{min}\lambda_K$. Using $A\lambda_K/(4\pi)\approx K$, we can use the leading tail estimate $Ke^{-x}/x$ to screen candidate times for truncation error. We can then compare the fitted coefficients across neighboring windows while keeping the upper endpoint within the range where the short-time expansion is accurate.

We computed $60,000$ numerical eigenvalues for each of the $100$ held-out triangles. Every fit used $100$ logarithmically spaced times. The table counts compatible fits and strict reconstructions with a relative vertex error of at most $2\%$ after alignment. Both counts are out of all $100$ triangles.

| Fit | Time window | Compatible fits | Strict reconstructions within 2% |
|---|---|---:|---:|
| Three-term fit | $[10^{-4},\,2\cdot10^{-4}]$ | 51 | 36 |
| With two-term Weyl correction | $[10^{-4},\,2\cdot10^{-4}]$ | 70 | 48 |
| Three-term fit, shifted window | $[0.005,\,0.01]$ | 97 | 97 |

The window in the last row gave the highest pass count for strict inversion in an exploratory sweep over those same triangles. One triangle from the set shows how a shift can change the fit. In the original window, $t\_{min}\lambda_K \approx 11.13$. The fitted corner coefficient was incompatible with a triangle, and the isosceles fallback gave a relative error of $24.86\%$. Shifting to the interval $[2.5\cdot 10^{-4}, 5 \cdot 10^{-4}]$ raised the cutoff exponent to $27.83$. With the same eigenvalues, strict inversion then recovered a scalene triangle with a relative error of $0.0068\%$.

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/heat-trace-time-window.html' | relative_url }}"
    width="100%"
    height="390"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="Reconstructing the same triangle at different time windows">
  </iframe>
</d-figure>

</details>

Even though this task is well-posed, deep learning is still useful here. The main gain comes from computational asymmetry: the forward solver is typically a fast, well-understood numerical method, while going backward requires complicated optimization. It can be much easier to generate data with the forward solver and fit a neural network than to run direct optimization every time. As our results show, when this works, it is dramatically faster.

## Isospectral drums of Buser, Conway, Doyle, and Semmler

Triangles failed us, so we will build a dedicated adversarial dataset. We begin with the observation that the Gordon, Webb, and Wolpert isospectral drums can be folded from a single triangle <d-cite key="gordon1996you"></d-cite>. In the starting frame below, its sides are marked in red, green, and blue. Buser, Conway, Doyle, and Semmler showed in <d-cite key="buser2010some"></d-cite> that the pair remains isospectral even if this triangle is distorted—the animation illustrates one such family of shapes.

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/gww_animation.html' | relative_url }}"
      width="100%"
      height="445"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="smooth parametric family of GWW drums">
  </iframe>
</d-figure>

This property suggests a recipe to construct a dataset with baked-in non-uniqueness: (i) sample an arbitrary triangle; (ii) fold it in two prescribed ways to get the GWW I and II drums; (iii) select one drum at random and add it to the training set. A few isospectral pairs used to generate the dataset are shown below.

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/BCDS-dataset.html' | relative_url }}"
      width="100%"
      height="370"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="dataset with BCDS drums">
  </iframe>
</d-figure>

Regression is already familiar, so why not try it first?

**Regression again**

To take non-uniqueness into account, we slightly alter the metric and report the relative error to the **closer** of the two isospectral drums, normalized by the relative distance between them:<d-footnote>To make the error well-defined, we consider only samples with $e(\text{target}_1, \text{target}_2)\geq 0.1$.</d-footnote>

$$
e_{\text{best}} = \min\limits_{i=1, 2}\left(\frac{e(\text{predicted}, \text{target}_i)}{e(\text{target}_1, \text{target}_2)}\right), \text{ where } e(A, B) = \frac{\left\|A - B\right\|}{\left\|B\right\|}.
$$

Even with this favorable metric, regression gets $\approx 27\%$ on average—not far from the $\approx 41\%$ scored by a naive predictor that always outputs the average of the two drums. Looking at the regression outputs below, we can directly see that it produces a blurry average between the two drums, even though only one of them was available during training.

<!-- As a reference, we also report the same metrics for a predictor that always outputs the average of the GWW pair.

| | min (%) | median (%) | mean (%) | max (%) |
| :---: | :---: | :---: | :---: | :---: |
| regression | $1.32$ | $30.71$ | $29.54$ | $615.79$ |
| average drum | $6.29$ | $39.84$ | $40.51$ | $640.11$ |

<div class="caption">
    Error (%) is measured as $\min\limits_{i=1, 2}\,e(\text{predicted}, \text{target}_i) / e(\text{target}_1, \text{target}_2)$ where $e$ is a relative error.
</div>

At last, we got something interesting: regression failed! The performance is close to the average predictor. This becomes especially clear if we look at the regression outputs. -->

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/gww_three_drums_samples.html' | relative_url }}"
    width="100%"
    height="290"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="isospectral pair and the drum predicted by regression">
  </iframe>
</d-figure>

<!-- Most of the time, regression leads to a blurry average between the two drums, even though it was never exposed to both of them during training. -->

To explain this behavior, it is useful to build a conceptual model of our dataset, shown in the figure below. The relation between drum shape and spectrum is given by a parabola lying on its side: the shape uniquely defines the spectrum, but the same spectrum corresponds to exactly two drums, unless we reach a special point where these two drums coincide. The red points are the drums alternating between GWW I and GWW II that we observe and use to train the model.

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/conceptual_picture_reg.html' | relative_url }}"
    width="50%"
    height="315"
    style="border: none; overflow: hidden; border-radius: 8px; display: block; margin: 0 auto;"
    loading="lazy"
    title="conceptual model of the isospectral dataset">
  </iframe>
</d-figure>


Notice that the fitted curve (red line) produces a blurry prediction each time it crosses the space between the branches. At these points, the predicted shape does not correspond to either of the isospectral drums.

A natural solution then is to encourage the model to consistently prefer one drum from the pair—or to impose a prior on what kind of shape we want. This approach is known as *regularization*.

**Regularization**

The most well-known example is, perhaps, a Tikhonov regularization for linear problems.

| method | min (%) | median (%) | mean (%) | max (%) |
| :---: | :---: | :---: | :---: | :---: |
| average drum | $6.29$ | $40.83$ | $40.65$ | $87.20$ |
| regression | $1.32$ | $29.95$ | $26.99$ | $50.70$ |
| angle regularization | $6.29$ | $40.83$ | $40.65$ | $87.20$ |
| GWW prior and area regularization | $0.11$ | $3.19$ | $8.03$ | $53.60$ |
| perfect regularization |$0.12$ | $0.38$ | $0.50$ | $4.73$ |

<div class="caption">
    Relative error to the closer of the two isospectral drums (%) for regression, realistic and perfect regularisations.
</div>

The idea of the regularization is to make solution unique. Instead one may want to keep all admissible solutions. One way to do that is a probabilistic or Bayesian formulation.

**Probabilistic approach**

<d-figure>
  <iframe
    src="{{ 'assets/html/2027-04-30-deep-drums/gww_diffusion_CFG_samples_shift.html' | relative_url }}"
    width="100%"
    height="290"
    style="border: none; overflow: hidden; border-radius: 8px;"
    loading="lazy"
    title="isospectral pair and the drum predicted by CFG diffusion">
  </iframe>
</d-figure>

Relative errors for probabilistic methods are averaged over $20$ draws.

| method | min (%) | median (%) | mean (%) | max (%) |
| :---: | :---: | :---: | :---: | :---: |
| best regularization | $0.11$ | $3.19$ | $8.03$ | $53.60$ |
| conditional flow matching | $0.76$ | $3.10$ | $4.86$ | $71.51$ |
| conditional diffusion | $0.53$ | $1.50$ | $2.77$ | $38.22$ |
| diffusion CFG | $0.53$ | $1.58$ | $2.93$ | $31.14$ |

## Triangular drums with incomplete information

## Closing remarks
