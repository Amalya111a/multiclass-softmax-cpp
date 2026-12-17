// Multinomial logistic regression (softmax) trained with gradient descent.
// Example problem: classify wine into one of 3 cultivars (K = 3, f = 13 features).
// Usage: ./wine_mlr wine.csv
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;
using Vec = vector<double>;
using Mat = vector<Vec>;

struct Dataset {
    Mat X;
    vector<int> y;
};

// ---------- Data ----------
Dataset loadCSV(const string& path) {
    Dataset d;
    ifstream in(path);
    string line;
    while (getline(in, line)) {
        if (line.empty()) continue;
        stringstream ss(line);
        string cell;
        Vec row;
        while (getline(ss, cell, ',')) row.push_back(stod(cell));
        d.y.push_back(static_cast<int>(row.back()));
        row.pop_back();
        d.X.push_back(row);
    }
    return d;
}

Dataset subset(const Dataset& d, const vector<int>& idx) {
    Dataset s;
    for (int i : idx) { s.X.push_back(d.X[i]); s.y.push_back(d.y[i]); }
    return s;
}

// z-score using train statistics only (no peeking at the test set)
void standardize(Dataset& train, Dataset& test) {
    size_t f = train.X[0].size();
    for (size_t j = 0; j < f; ++j) {
        double mean = 0, var = 0;
        for (auto& r : train.X) mean += r[j];
        mean /= train.X.size();
        for (auto& r : train.X) var += (r[j] - mean) * (r[j] - mean);
        double sd = sqrt(var / train.X.size());
        if (sd < 1e-12) sd = 1;
        for (auto& r : train.X) r[j] = (r[j] - mean) / sd;
        for (auto& r : test.X) r[j] = (r[j] - mean) / sd;
    }
}

// ---------- Model ----------
class SoftmaxRegression {
public:
    SoftmaxRegression(int K, int f) : K(K), f(f), W(K, Vec(f, 0.0)), b(K, 0.0) {}

    // y_hat = softmax(Wx + b)   (Eq. 4.36)
    Vec predictProba(const Vec& x) const {
        Vec z(K);
        for (int k = 0; k < K; ++k)
            z[k] = inner_product(W[k].begin(), W[k].end(), x.begin(), b[k]);
        double m = *max_element(z.begin(), z.end());  // numerical stability
        double sum = 0;
        for (auto& v : z) { v = exp(v - m); sum += v; }
        for (auto& v : z) v /= sum;
        return z;
    }

    int predict(const Vec& x) const {
        Vec p = predictProba(x);
        return int(max_element(p.begin(), p.end()) - p.begin());
    }

    // Mean cross-entropy loss: -log y_hat_c   (Eq. 4.39)
    double loss(const Dataset& d) const {
        double L = 0;
        for (size_t i = 0; i < d.X.size(); ++i)
            L -= log(max(predictProba(d.X[i])[d.y[i]], 1e-15));
        return L / d.X.size();
    }

    // Batch gradient descent: dL/dw_{k,i} = -(y_k - y_hat_k) x_i   (Eq. 4.41)
    void train(const Dataset& d, double lr, int epochs, bool verbose = false) {
        size_t n = d.X.size();
        for (int e = 0; e < epochs; ++e) {
            Mat gW(K, Vec(f, 0.0));
            Vec gb(K, 0.0);
            for (size_t i = 0; i < n; ++i) {
                Vec p = predictProba(d.X[i]);
                for (int k = 0; k < K; ++k) {
                    double err = (d.y[i] == k ? 1.0 : 0.0) - p[k];  // y_k - y_hat_k
                    for (int j = 0; j < f; ++j) gW[k][j] -= err * d.X[i][j];
                    gb[k] -= err;
                }
            }
            for (int k = 0; k < K; ++k) {
                for (int j = 0; j < f; ++j) W[k][j] -= lr * gW[k][j] / n;
                b[k] -= lr * gb[k] / n;
            }
            if (verbose && (e % 100 == 0 || e == epochs - 1))
                cout << "  epoch " << setw(4) << e << "  loss = " << fixed
                     << setprecision(4) << loss(d) << "\n";
        }
    }

private:
    int K, f;
    Mat W;
    Vec b;
};

// ---------- Evaluation ----------
struct Report {
    Mat cm;  // cm[system][gold]
    double accuracy, macroP, macroR, macroF1, microP;
};

Report evaluate(const SoftmaxRegression& m, const Dataset& d, int K) {
    Report r;
    r.cm.assign(K, Vec(K, 0));
    for (size_t i = 0; i < d.X.size(); ++i) r.cm[m.predict(d.X[i])][d.y[i]]++;
    double tpAll = 0, total = d.X.size(), sp = 0, sr = 0, sf = 0;
    for (int c = 0; c < K; ++c) {
        double tp = r.cm[c][c], rowSum = 0, colSum = 0;
        for (int j = 0; j < K; ++j) { rowSum += r.cm[c][j]; colSum += r.cm[j][c]; }
        double P = rowSum ? tp / rowSum : 0, R = colSum ? tp / colSum : 0;
        double F = (P + R) ? 2 * P * R / (P + R) : 0;
        sp += P; sr += R; sf += F; tpAll += tp;
    }
    r.accuracy = tpAll / total;
    r.macroP = sp / K; r.macroR = sr / K; r.macroF1 = sf / K;
    r.microP = tpAll / total;  // micro precision = micro recall = accuracy for single-label
    return r;
}

void printReport(const Report& r, int K, const vector<string>& names) {
    cout << "Confusion matrix (rows = system, cols = gold):\n        ";
    for (int j = 0; j < K; ++j) cout << setw(10) << names[j];
    cout << "\n";
    for (int i = 0; i < K; ++i) {
        cout << setw(8) << names[i];
        for (int j = 0; j < K; ++j) cout << setw(10) << int(r.cm[i][j]);
        cout << "\n";
    }
    cout << "\nPer class:\n";
    for (int c = 0; c < K; ++c) {
        double tp = r.cm[c][c], rs = 0, cs = 0;
        for (int j = 0; j < K; ++j) { rs += r.cm[c][j]; cs += r.cm[j][c]; }
        double P = rs ? tp / rs : 0, R = cs ? tp / cs : 0, F = (P + R) ? 2 * P * R / (P + R) : 0;
        cout << "  " << setw(8) << names[c] << "  precision=" << fixed << setprecision(3) << P
             << "  recall=" << R << "  F1=" << F << "\n";
    }
    cout << "\nmacro: P=" << r.macroP << " R=" << r.macroR << " F1=" << r.macroF1
         << "\nmicro: P=R=" << r.microP << "\naccuracy=" << r.accuracy << "\n";
}

// ---------- 10-fold cross-validation inside the training set (Sec. 4.10) ----------
double crossValidate(const Dataset& train, int K, int f, double lr, int epochs, int folds = 10) {
    int n = train.X.size();
    vector<int> idx(n);
    iota(idx.begin(), idx.end(), 0);
    mt19937 rng(7);
    shuffle(idx.begin(), idx.end(), rng);
    double sumErr = 0;
    for (int k = 0; k < folds; ++k) {
        vector<int> tr, dev;
        for (int i = 0; i < n; ++i) (i % folds == k ? dev : tr).push_back(idx[i]);
        Dataset a = subset(train, tr), b = subset(train, dev);
        standardize(a, b);
        SoftmaxRegression m(K, f);
        m.train(a, lr, epochs);
        sumErr += 1.0 - evaluate(m, b, K).accuracy;
    }
    return sumErr / folds;
}

int main(int argc, char** argv) {
    string path = argc > 1 ? argv[1] : "wine.csv";
    Dataset all = loadCSV(path);
    const int K = 3, f = all.X[0].size();
    const vector<string> names = {"cultivar0", "cultivar1", "cultivar2"};
    const double lr = 0.5;
    const int epochs = 500;

    // 80/20 train/test split, fixed seed
    vector<int> idx(all.X.size());
    iota(idx.begin(), idx.end(), 0);
    mt19937 rng(42);
    shuffle(idx.begin(), idx.end(), rng);
    size_t nTrain = idx.size() * 8 / 10;
    Dataset train = subset(all, vector<int>(idx.begin(), idx.begin() + nTrain));
    Dataset test = subset(all, vector<int>(idx.begin() + nTrain, idx.end()));

    cout << "Samples: " << all.X.size() << ", features: " << f << ", classes: " << K
         << "\nTrain: " << train.X.size() << ", test: " << test.X.size() << "\n\n";

    cout << "10-fold CV error rate (inside train set): " << fixed << setprecision(4)
         << crossValidate(train, K, f, lr, epochs) << "\n\n";

    standardize(train, test);
    SoftmaxRegression model(K, f);
    cout << "Training (lr=" << lr << ", epochs=" << epochs << "):\n";
    model.train(train, lr, epochs, true);

    cout << "\n=== Train set ===\n";
    printReport(evaluate(model, train, K), K, names);
    cout << "\n=== Test set ===\n";
    printReport(evaluate(model, test, K), K, names);
    return 0;
}
