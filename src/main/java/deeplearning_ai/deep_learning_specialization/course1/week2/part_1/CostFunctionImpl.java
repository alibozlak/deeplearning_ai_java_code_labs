package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

public class CostFunctionImpl implements CostFunction {

    private static CostFunction costFunction;
    private final LossFunction lossFunction;

    private CostFunctionImpl(){
        this.lossFunction = LossFunctionImpl.create();
    }

    public static CostFunction create(){
        if (costFunction == null) 
            costFunction = new CostFunctionImpl();
        return costFunction;
    }

    @Override
    public double calculateCost(Double[][] featureMatrix, Double[] targets, LogisticRegression logisticRegression) {
        int m = targets.length;
        Double cost = 0.0;
        for (int i = 0; i < m; i++)
            cost += this.lossFunction.calculateLoss(featureMatrix[i], targets[i], logisticRegression);     

        return (double)cost / m;
    }
}
