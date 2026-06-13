import os
import random
import re
import sys

# PageRank algorithm parameters
DAMPING = 0.85      # Damping factor (probability of following links vs. random jump)
SAMPLES = 10000     # Number of samples for the Monte Carlo simulation method


def main():
    """
    Main function to run PageRank calculation using two different methods:
    1. Random sampling (Monte Carlo simulation)
    2. Iterative algorithm (power iteration)
    """
    # Validate command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python pagerank.py corpus")
    
    # Parse the corpus (web page links) from the given directory
    corpus = crawl(sys.argv[1])
    
    # Calculate PageRank using random sampling method
    ranks = sample_pagerank(corpus, DAMPING, SAMPLES)
    print(f"PageRank Results from Sampling (n = {SAMPLES})")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")
    
    # Calculate PageRank using iterative method
    ranks = iterate_pagerank(corpus, DAMPING)
    print(f"PageRank Results from Iteration")
    for page in sorted(ranks):
        print(f"  {page}: {ranks[page]:.4f}")


def crawl(directory):
    """
    Parse a directory of HTML pages and create a corpus (dictionary) of links.
    
    Args:
        directory (str): Path to directory containing HTML files
        
    Returns:
        dict: Dictionary where keys are page filenames and values are sets
              of linked pages from that page.
    """
    pages = dict()
    
    # Iterate through all files in the directory
    for filename in os.listdir(directory):
        # Process only HTML files
        if not filename.endswith(".html"):
            continue
        
        # Read the HTML file content
        with open(os.path.join(directory, filename)) as f:
            contents = f.read()
            # Extract all href links from anchor tags
            links = re.findall(r"<a\s+(?:[^>]*?)href=\"([^\"]*)\"", contents)
            # Store links, removing self-references
            pages[filename] = set(links) - {filename}
    
    # Filter out links that don't point to valid pages in the corpus
    for filename in pages:
        pages[filename] = set(
            link for link in pages[filename]
            if link in pages  # Only keep links to other pages in the corpus
        )
    
    return pages


def transition_model(corpus, page, damping_factor):
    """
    Calculate the probability distribution for the next page visit.
    
    Implements the PageRank formula for a random surfer:
    - With probability (1 - damping_factor), jump to any random page
    - With probability damping_factor, follow one of the links from current page
    - If current page has no links, surfer randomly jumps to any page
    
    Args:
        corpus (dict): The corpus of web pages and their links
        page (str): The current page
        damping_factor (float): Probability of following links (vs. random jump)
        
    Returns:
        dict: Probability distribution for next page visit
    """
    distribution = {}
    pages = list(corpus.keys())
    n = len(pages)  # Total number of pages
    
    # Special case: if current page has no outgoing links
    if len(corpus[page]) == 0:
        # Equal probability for all pages
        for p in pages:
            distribution[p] = 1 / n
        return distribution
    
    # Initialize with random jump probability
    for p in pages:
        distribution[p] = (1 - damping_factor) / n
    
    # Add probabilities for following links from current page
    links = corpus[page]
    for link in links:
        distribution[link] += damping_factor / len(links)
    
    return distribution


def sample_pagerank(corpus, damping_factor, n):
    """
    Calculate PageRank using Monte Carlo simulation (random sampling).
    
    Simulates a random surfer browsing the web and counts visit frequencies.
    
    Args:
        corpus (dict): The corpus of web pages and their links
        damping_factor (float): Probability of following links (vs. random jump)
        n (int): Number of samples to generate
        
    Returns:
        dict: PageRank values for each page
    """
    pages = list(corpus.keys())
    
    # Initialize visit counts for all pages
    counts = {page: 0 for page in pages}
    
    # Start from a random page
    current_page = random.choice(pages)
    counts[current_page] += 1
    
    # Generate samples
    for _ in range(1, n):
        # Get transition probabilities from current page
        probabilities = transition_model(corpus, current_page, damping_factor)
        
        # Randomly choose next page based on transition probabilities
        current_page = random.choices(
            population=list(probabilities.keys()),
            weights=list(probabilities.values()),
            k=1
        )[0]
        
        # Count the visit
        counts[current_page] += 1
    
    # Calculate PageRank as visit frequency
    pagerank = {}
    for page in counts:
        pagerank[page] = counts[page] / n
    
    return pagerank


def iterate_pagerank(corpus, damping_factor):
    """
    Calculate PageRank using the iterative algorithm (power iteration).
    
    Repeatedly applies the PageRank formula until convergence.
    
    Args:
        corpus (dict): The corpus of web pages and their links
        damping_factor (float): Probability of following links (vs. random jump)
        
    Returns:
        dict: Converged PageRank values for each page
    """
    pages = list(corpus.keys())
    n = len(pages)
    
    # Initialize PageRank values equally
    pagerank = {page: 1 / n for page in pages}
    
    # Iterate until convergence
    while True:
        new_pagerank = {}
        max_change = 0  # Track the maximum change in PageRank values
        
        # Calculate new PageRank for each page
        for page in pages:
            # Sum contributions from pages linking to current page
            total = 0
            for other_page in pages:
                # If other_page has no links, it distributes its PageRank equally
                if len(corpus[other_page]) == 0:
                    total += pagerank[other_page] / n
                # If other_page links to current page
                elif page in corpus[other_page]:
                    total += pagerank[other_page] / len(corpus[other_page])
            
            # Apply PageRank formula
            new_pagerank[page] = (1 - damping_factor) / n + damping_factor * total
            
            # Update maximum change
            max_change = max(max_change, abs(new_pagerank[page] - pagerank[page]))
        
        # Update PageRank values for next iteration
        pagerank = new_pagerank
        
        # Check for convergence (stop when changes are very small)
        if max_change < 0.001:
            break
    
    return pagerank


if __name__ == "__main__":
    main()

