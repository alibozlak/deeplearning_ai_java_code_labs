package deeplearning_ai.deep_learning_specialization.course1.week2.part_1;

import java.util.function.Function;

public interface SigmoidFunction extends Function<Double, Double> {

    double calculateDerivative(Double z);
}
