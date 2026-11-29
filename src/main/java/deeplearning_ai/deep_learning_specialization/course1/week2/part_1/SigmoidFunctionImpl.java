package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

public class SigmoidFunctionImpl implements SigmoidFunction {

    private static SigmoidFunction sigmoidFunction;

    private SigmoidFunctionImpl(){}

    public static SigmoidFunction create(){
        if (sigmoidFunction == null)
            sigmoidFunction = new SigmoidFunctionImpl();
        return sigmoidFunction;
    }

    @Override
    public Double apply(Double z) {
        return 1 / (1 + Math.exp(-z));
    }

    /**    
     * sigmoid(z) = 1 / (1 + e^(-z)) = e^z / (1 + e^z). <br>
     * u := 1 + e^z, sigmoid(z) = (u - 1)/u <br>
     * d_sigmoid(z)/dz = d_sigmoid(z)/du * du/dz (<b>Chain Rule</b>) <br>
     * d_sigmoid(z)/du = 1/(u^2), du/dz = e^z. <br>
     * Result = e^z/u^2 = (u-1)/u^2  
     */
    @Override
    public double calculateDerivative(Double z) {
        Double u = Math.exp(z) + 1;
        return (u-1)/Math.pow(u,2);
    }
    
}
