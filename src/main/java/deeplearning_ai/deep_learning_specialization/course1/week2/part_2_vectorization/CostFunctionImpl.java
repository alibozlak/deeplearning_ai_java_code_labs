package deeplearning_ai.deep_learning_specialization.course1.week2.part_2_vectorization;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

public class CostFunctionImpl implements CostFunction {

    private static CostFunction costFunction;

    private CostFunctionImpl(){}

    public static CostFunction create(){
        if (costFunction == null)
            costFunction = new CostFunctionImpl();
        return costFunction;
    }

    @Override
    public INDArray dL_dz(LogisticRegression logisticRegression, INDArray datasetFeatureMatrix, INDArray targets) {
        INDArray yHatVector = logisticRegression.applyAll(datasetFeatureMatrix);
        return yHatVector.sub(targets);
    }

    @Override
    public INDArray dJ_dw_vector(
        LogisticRegression logisticRegression,
        INDArray datasetFeatureMatrix,
        INDArray targets
    ) {
        INDArray dL_dz_vector = this.dL_dz(logisticRegression, datasetFeatureMatrix, targets);
        long m = dL_dz_vector.length();

        dL_dz_vector = dL_dz_vector.reshape(1, m);      // <--- Vector converted a row matrix
        INDArray dJdw_rowMatrix = dL_dz_vector.mmul(datasetFeatureMatrix).divi(m);    // <--- (1, n) dimension 
        dJdw_rowMatrix = dJdw_rowMatrix.reshape(-1);         // <---  Row matrix converted a vector again.

        return dJdw_rowMatrix;
    }

    @Override
    public double dJ_db(
        LogisticRegression logisticRegression, 
        INDArray datasetFeatureMatrix, 
        INDArray targets
    ) {
        INDArray dL_dz_vector = this.dL_dz(logisticRegression, datasetFeatureMatrix, targets);
        double dJdb = dL_dz_vector.meanNumber().doubleValue();
        
        return dJdb;
    }

    @Override
    public double calculateCost(
        LogisticRegression logisticRegression, 
        INDArray datasetFeatureMatrix,
        INDArray targets
    ) {
        INDArray yHatVector = logisticRegression.applyAll(datasetFeatureMatrix);
        
        INDArray yHatVector2 = yHatVector.mul(-1).addi(1);
        Transforms.log(yHatVector2, false);
        INDArray yVector2 = targets.mul(-1).addi(1);
        yHatVector2.muli(yVector2).muli(-1);

        Transforms.log(yHatVector, false);
        yHatVector.muli(targets).muli(-1);

        yHatVector.addi(yHatVector2);
        return yHatVector.meanNumber().doubleValue();
    }

    
}
