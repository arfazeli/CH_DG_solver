# CHNS DG Solver

Monolithic DG solver for the Cahn-Hilliard Navier-Stokes system.

## Usage

```bash
# for running a simulation
python chns.py

# for post processing
python post_process.py
```

## Models

### ModelH — matched densities (`rho1 == rho2`, `eta1 == eta2`)

$$\rho \, \partial_t \mathbf{u} + \rho \, (\mathbf{u} \cdot \nabla) \mathbf{u} - \nabla \cdot (2\eta \, D(\mathbf{u})) + \nabla p = \mu \, \nabla c + \rho \, \mathbf{g}$$

$$\nabla \cdot \mathbf{u} = 0$$

$$\partial_t c + \mathbf{u} \cdot \nabla c = \nabla \cdot (M_\text{mob} \, \nabla \mu)$$

$$\mu = \frac{\hat{\sigma}}{\varepsilon} (c^3 - c) - \hat{\sigma} \, \varepsilon \, \Delta c$$

### ModelAGG — different densities (Abels, Garcke, Grün 2011, arXiv:1104.1336)

Variable coefficients:

$$\rho(c) = \frac{\rho_2 - \rho_1}{2} \, c + \frac{\rho_1 + \rho_2}{2}, \qquad \eta(c) = \frac{\eta_2 - \eta_1}{2} \, c + \frac{\eta_1 + \eta_2}{2}$$

$$\tilde{\mathbf{J}} = -\frac{\rho_2 - \rho_1}{2} \, M_\text{mob} \, \nabla \mu$$

Governing equations (eqs. 2.34–2.37):

$$\rho(c) \, \partial_t \mathbf{u} + \bigl((\rho(c) \, \mathbf{u} + \tilde{\mathbf{J}}) \cdot \nabla\bigr) \mathbf{u} - \nabla \cdot (2\eta(c) \, D(\mathbf{u})) + \nabla p = \mu \, \nabla c + \rho(c) \, \mathbf{g}$$

$$\nabla \cdot \mathbf{u} = 0$$

$$\partial_t c + \mathbf{u} \cdot \nabla c = \nabla \cdot (M_\text{mob} \, \nabla \mu)$$

$$\mu = \frac{\hat{\sigma}}{\varepsilon}(c^3 - c) - \hat{\sigma} \, \varepsilon \, \Delta c$$

Reduces to ModelH when `rho1 == rho2` and `eta1 == eta2`.

## Tests

```bash
pytest tests/ -v
```

## Sample Output : spinodal IC

![spinodal_interface](anim/CHNS_H_deformed_interface.gif)

## References
1. Hohenberg, Pierre C., and Bertrand I. Halperin. "Theory of dynamic critical phenomena." Reviews of Modern Physics 49.3 (1977): 435.
2. Abels, Helmut, Harald Garcke, and Günther Grün. "Thermodynamically consistent, frame indifferent diffuse interface models for incompressible two-phase flows with different densities." Mathematical Models and Methods in Applied Sciences 22.03 (2012): 1150013.
