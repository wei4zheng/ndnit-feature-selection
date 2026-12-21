"""Normal rejection probabilities at the margin, by one-dimensional quadrature."""
import json
from math import exp, log1p, pi, sin, sqrt
from pathlib import Path

from scipy.integrate import quad
from scipy.stats import t


def probability(spectrum, mean_var, j, c, critical):
    """Integrate the normal tail for independent scaled chi-squares in the residual sum."""
    if mean_var <= 0 or 1/j+c <= 0 or any(lam < 0 for lam, df in spectrum if df):
        raise ValueError('invalid mean variance, correction or residual eigenvalue')
    scale = critical**2*(1/j+c)/((j-1)*mean_var)
    terms = [(scale*lam, -df/2) for lam, df in spectrum if df and lam]

    def integrand(theta):
        # Normal upper tail at x >= 0 integrated in polar coordinates.
        u = sin(theta)**2
        return exp(sum(power*log1p(a/u) for a, power in terms))/pi

    value, error = quad(integrand, 0, pi/2, epsabs=2e-14, epsrel=2e-13)
    if error > 1e-12:
        raise ArithmeticError(f'quadrature error estimate {error}')
    return value if critical >= 0 else 1-value


def level(within, between, r=2, v=5, c=.25, alpha=.05, adjusted=False):
    """Allow the limiting case of zero variance between repetition contrasts."""
    j, m = r*v, r*(v-1)
    if r < 1 or v < 2 or not 0 < alpha < 1 or within >= 1:
        raise ValueError('invalid design, alpha or within correlation')
    h = 1+(v-1)*within
    b = h-v*between if r > 1 else 0.
    if -1e-14 < b < 0:
        b = 0.
    mean_var = (h+(r-1)*v*between)/j
    critical = t.isf(alpha, m if adjusted else j-1)
    return probability([(1-within, m), (b, r-1)], mean_var, j, c, critical)


def bounds(rho, r=2, v=5, c=.25, alpha=.05, adjusted=False):
    """Lower and upper bounds when the within correlation is no larger."""
    j, m = r*v, r*(v-1)
    if not -1/(j-1) < rho < 1 or 1/j+c <= 0 or not 0 < alpha < .5:
        raise ValueError('invalid average correlation, correction or alpha')
    kappa = sqrt((1/j+rho/(1-rho))/(1/j+c))
    x = t.isf(alpha, m if adjusted else j-1)/kappa
    return float(t.sf(x, j-1)), float(t.sf(x, m))


def main():
    print('rho_bar=.2:', '%.10f %.10f' % bounds(.2))
    print('(.11, .27): %.10f' % level(.11, .27))
    print('n share within between lower exact upper')
    source = Path(__file__).resolve().parent/'paper_results'/'simulation.json'
    for row in json.loads(source.read_text('utf8')):
        if row['target'] == .020:
            corr = row['correlation']
            w, b = corr['within'], corr['between']
            low, high = bounds((4*w+5*b)/9)
            print(row['n'], row['share'], *(f'{x:.10f}' for x in (w, b, low, level(w, b), high)))


if __name__ == '__main__':
    main()
