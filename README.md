# Movie & Sphere Recommendation System

# 1. Project Overview

This project explores how recommendation systems can help users discover communities and Spheres based on their interests, inspired by the way Dahype works.

On a platform like Dahype, users join different Spheres depending on what they are interested in. A recommendation system can help them discover relevant Spheres instead of having to search for everything themselves.

Since actual Dahype user activity was not available, I used the MovieLens latest-small dataset to build and experiment with different recommendation approaches.

For this project, I made the following assumptions:

- Each movie represents a Sphere.
- Each rating represents a user's interaction or membership in that Sphere.
- Users who interact with similar movies are assumed to have similar interests.

The main aim was to build a basic recommendation system, try different approaches, compare their results and understand how they handle situations such as new users and newly created Spheres.

# 2. Dataset

I used the *MovieLens latest-small dataset*, which contains:

-- 610 unique users
-- 9,742 movies
--  100,836 user ratings

The two main files used are:

--  *ratings.csv* – Contains user IDs, movie IDs, ratings and timestamps.
--  *movies.csv* – Contains movie IDs, titles and genres.

The ratings data was divided into 80% training data and 20% testing data.

An important assumption in this project is that a rating is treated as an interaction rather than using its numerical value to predict how much a user likes a movie. This allows the problem to be treated more like users joining or interacting with Spheres.

# 3. Recommendation Models

I experimented with five different recommendation approaches.

# Model 1: Popularity-Based Recommendation

I started with a simple popularity-based model to establish a baseline.

It counts how many unique users interacted with each movie and recommends the most popular ones.

This approach does not consider individual preferences, but it is useful *when a new user joins and the system has no information about their interests*.

# Model 2: User-Based Collaborative Filtering

The next approach was User-Based Collaborative Filtering.

The idea is simple: users who have interacted with similar movies may also be interested in other movies that they have not watched yet.

I created a user-item interaction matrix and used cosine similarity to find users with similar interaction patterns.

The system then uses the activity of similar users to generate recommendations, excluding movies the target user has already interacted with.

This turned out to be the strongest individual model in my evaluation.

# Model 3: Friends-Based Recommendation

Since Dahype is a social platform, recommendations from friends can also be useful.

To experiment with this, I created a small simulated friendship network because the MovieLens dataset does not provide actual friendship information.

The system checks which movies a user's friends have interacted with and recommends those that the user has not interacted with yet.

This is a basic implementation of how social connections could help users discover new Spheres.

# Model 4: Content-Based Filtering

Unlike Collaborative Filtering, this approach focuses on the characteristics of the movies themselves.

I used movie genres as features and converted them into numerical representations using *MultiLabelBinarizer*.

Based on the genres of movies a user has interacted with, I created a user interest profile. Cosine similarity is then used to find movies with similar genre profiles.

One advantage of this approach is that it can *recommend movies even when they have no interaction history, provided their genre information is available*.

# Model 5: Hybrid Recommendation

After experimenting with the individual approaches, I tried combining Collaborative Filtering and Content-Based Filtering.

Both models generate recommendation scores, which are normalised and combined using the following formula:

**Hybrid Score = 0.8 × Collaborative Score + 0.2 × Content Score**

I gave more weight to Collaborative Filtering because it performed better in the initial evaluation.

The idea was to see whether combining user behaviour with movie information could produce better recommendations than relying on either approach alone.

# 4. Handling Cold-Start Problems

One challenge with recommendation systems is that they often have very little information to work with when a new user or a new item enters the platform.

I explored two such situations.

# A. When a New User Joins

A new user has no interaction history, so the system cannot calculate their similarity with existing users.

For this situation, I used the popularity-based approach to recommend movies that have been interacted with by the largest number of users.

This provides a starting point until the user begins interacting with different Spheres.

# B. When a New Sphere Is Created

A newly created Sphere has no members or interaction history.

To address this, I used its genre information to create a feature vector and compared it with the interest profiles of existing users using cosine similarity.

The system then identifies users whose interests are closest to the new Sphere.

This could help a platform identify potential early members for a newly created Sphere, even before it has an established community.

# 5. Model Evaluation

I evaluated the models using two metrics: Precision@10 and Recall@10.

- **Precision@10:** Out of the top 10 recommendations, how many were actually present in the user's test interactions?
- **Recall@10:** Out of all the movies a user interacted with in the test data, how many were included in the top 10 recommendations?

The results are averaged across users.
# Results

| Model                              | Precision@10 | Recall@10 |
|------------------------------------|-------------:|----------:|
| Popularity-Based                   |        16.11%|     7.27% |
| User-Based Collaborative Filtering |        25.95%|    14.99% |
| Friends-Based                      |        2.00% |     0.43% |
| Content-Based Filtering            |        0.98% |     0.48% |
| Hybrid                             |         .93% |    15.09% |

# What the results tell me

Collaborative Filtering performed best among the individual models, achieving the highest precision. This suggests that users with similar interaction histories can provide a useful signal for making recommendations.

The Hybrid model achieved slightly higher recall than Collaborative Filtering, although the improvement was quite small. Its precision was marginally lower.

Content-Based Filtering did not perform particularly well with the current genre-based features. Genres alone may not provide enough information to capture a user's preferences accurately.

The Friends-Based model also produced low scores. However, this model was evaluated on only five users from a simulated friendship network, so its results are not directly comparable with the other models.

Overall, Collaborative Filtering was the strongest individual approach in this experiment.

# 6. Technologies Used

- **Python** – Main programming language.
- **Pandas** – Reading and manipulating the dataset.
- **NumPy** – Numerical operations.
- **Scikit-learn** – Train-test splitting, feature encoding and similarity calculations.
- **Cosine Similarity** – Measuring similarity between users and genre profiles.
- **MultiLabelBinarizer** – Converting movie genres into numerical features.
- **Collaborative Filtering** – Using user interaction patterns to generate recommendations.
- **Content-Based Filtering** – Using movie metadata to find relevant recommendations.
# 7. Project Structure

Dahype_AI_ML_Project/
│
├── main.py
├── README.md
├── Task1_Twitter_Algorithm.md
│
├── ml-latest-small/
│   ├── ratings.csv
│   ├── movies.csv
│   ├── links.csv
│   ├── tags.csv
│   └── README.txt
│
├── model_comparison.csv
├── user1_recommendations.csv
├── new_user_recommendations.csv
├── friends_recommendations.csv
└── hybrid_recommendations.csv


All five recommendation models, their evaluation and the recommendation functions are implemented in *main.py*.

The CSV files contain the generated model comparison and recommendation results. They are saved when the project is executed.

# 8. How to Run the Project

1. Clone or download the repository.
2. Make sure Python is installed.
3. Install the required libraries:

```bash
pip install pandas numpy scikit-learn
```

4. Place the extracted MovieLens latest-small dataset inside the project folder.
5. Run the project:

```bash
python main.py
```

The program generates recommendations, evaluates the models and saves the results as CSV files.

# 9. Limitations and Possible Improvements

There are a few things that could be improved in this implementation:

1. The content-based model currently relies only on movie genres. Using descriptions, tags or richer metadata could help generate more relevant recommendations.
2. The friendship network is simulated rather than based on actual social connections.
3. The test set contains 741 unique movies that do not appear in the training set. These unseen movies create a cold-start challenge, particularly for Collaborative Filtering, which depends on historical interactions.
4. The recommendation approaches are relatively simple. More advanced methods, such as matrix factorization, could be explored.
5. The Hybrid model uses fixed weights. Experimenting with different weights could help improve its performance.

# 10. Conclusion

Through this project, I got to experiment with different ways of building a recommendation system, starting with a simple popularity-based approach and gradually trying more personalised methods.

One interesting observation was that a more complex model does not necessarily perform better. Collaborative Filtering performed better than the other individual approaches, while combining it with Content-Based Filtering gave a small improvement in recall.

I also explored how a recommendation system could handle new users, newly created Spheres and recommendations based on friends' activity.

Although MovieLens is only a substitute for actual Dahype platform data, this project gave me a practical understanding of recommendation systems, user-item interactions, similarity measures, cold-start problems and model evaluation.

There is definitely room to improve the system, but this implementation provides a starting point for understanding how recommendation techniques could be used to help users discover relevant communities and Spheres.